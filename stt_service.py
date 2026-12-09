"""
Real-Time Multilingual Speech-to-Text (STT) Service.

Supports three streaming engines:
1. 'whisper'     - Self-deployed open-source faster-whisper (local, Hindi + English)
2. 'gemini_live' - Google Gemini Live API via google-genai (multilingual real-time)
3. 'deepgram'    - Deepgram Nova Multilingual streaming WebSocket
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import threading
import time
import wave
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import numpy as np

logger = logging.getLogger("stt-service")

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2  # int16 mono

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")

_HALLUCINATION_PHRASES = {
    "thank you.",
    "thank you",
    "thanks for watching.",
    "thanks for watching",
    "you",
    "bye.",
    "bye",
    "...",
    ".",
}

_whisper_lock = threading.Lock()
_whisper_model = None

EmitCallback = Callable[[dict[str, Any]], Awaitable[None]]


def classify_language(text: str, detected: Optional[str] = None, requested: str = "hi-en") -> str:
    """Classify transcript text as 'hi-en', 'hi', or 'en' based on script & detection."""
    has_devanagari = bool(_DEVANAGARI_RE.search(text or ""))
    has_latin = bool(_LATIN_RE.search(text or ""))

    if has_devanagari and has_latin:
        return "hi-en"
    if has_devanagari:
        return "hi"
    if detected in {"hi", "en"}:
        if requested == "hi-en" and detected == "hi":
            return "hi-en"
        return detected
    return requested if requested in {"hi-en", "hi", "en"} else "hi-en"


def is_whisper_installed() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def is_genai_installed() -> bool:
    try:
        from google import genai  # noqa: F401
        return True
    except ImportError:
        return False


def _get_whisper_model():
    """Lazily load and cache the local open-source faster-whisper model."""
    global _whisper_model
    with _whisper_lock:
        if _whisper_model is None:
            from faster_whisper import WhisperModel

            model_size = os.getenv("WHISPER_MODEL_SIZE", "small")
            device = os.getenv("WHISPER_DEVICE", "auto")
            compute_type = os.getenv("WHISPER_COMPUTE_TYPE")
            if not compute_type:
                compute_type = "int8" if device in {"cpu", "auto"} else "float16"

            if device == "auto":
                try:
                    import torch
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except Exception:
                    device = "cpu"
                if device == "cpu":
                    compute_type = "int8"

            logger.info("Loading local faster-whisper model '%s' on %s (%s)", model_size, device, compute_type)
            _whisper_model = WhisperModel(model_size, device=device, compute_type=compute_type)
        return _whisper_model


def _whisper_transcribe_pcm(
    pcm_int16: np.ndarray,
    *,
    requested_language: str = "hi-en",
    beam_size: int = 3,
    vad_filter: bool = True,
) -> tuple[str, str, Optional[float]]:
    """Run synchronous faster-whisper transcription on float32-normalized 16kHz audio."""
    model = _get_whisper_model()
    audio_f32 = pcm_int16.astype(np.float32) / 32768.0

    lang_arg: Optional[str] = None
    if requested_language in {"hi", "en"}:
        lang_arg = requested_language

    initial_prompt = (
        "Namaste, aaj ka weather bahut accha hai. Let's discuss the project update in Hindi and English."
        if requested_language == "hi-en"
        else None
    )

    segments, info = model.transcribe(
        audio_f32,
        language=lang_arg,
        task="transcribe",
        beam_size=beam_size,
        vad_filter=vad_filter,
        initial_prompt=initial_prompt,
        condition_on_previous_text=False,
    )

    collected_parts: list[str] = []
    no_speech_probs: list[float] = []
    for seg in segments:
        seg_text = (seg.text or "").strip()
        if not seg_text:
            continue
        no_speech_probs.append(float(getattr(seg, "no_speech_prob", 0.0)))
        if float(getattr(seg, "no_speech_prob", 0.0)) > 0.82:
            continue
        collected_parts.append(seg_text)

    text = " ".join(collected_parts).strip()
    if text.lower() in _HALLUCINATION_PHRASES:
        return "", requested_language, None

    avg_conf = None
    if no_speech_probs:
        avg_conf = round(max(0.0, 1.0 - (sum(no_speech_probs) / len(no_speech_probs))), 3)

    detected = getattr(info, "language", None)
    final_lang = classify_language(text, detected=detected, requested=requested_language)
    return text, final_lang, avg_conf


class BaseStreamingSession:
    """Common interface for real-time streaming STT sessions."""

    async def start(self) -> None:
        pass

    async def feed_audio(self, pcm_bytes: bytes) -> None:
        raise NotImplementedError

    async def flush(self) -> None:
        pass

    async def close(self) -> None:
        pass


class WhisperStreamingSession(BaseStreamingSession):
    """
    Self-deployed open-source real-time streaming STT using faster-whisper.
    Uses RMS energy VAD to emit fast interim transcripts while speaking and
    accurate final transcripts on speech pauses.
    """

    def __init__(self, emit: EmitCallback, language: str = "hi-en") -> None:
        self.emit = emit
        self.language = language
        self.rms_threshold = float(os.getenv("WHISPER_VAD_RMS", "0.010"))
        self.silence_finalize_sec = float(os.getenv("WHISPER_SILENCE_SEC", "1.0"))
        self.interim_interval_sec = float(os.getenv("WHISPER_INTERIM_SEC", "0.85"))
        self.max_utterance_sec = float(os.getenv("WHISPER_MAX_UTTERANCE_SEC", "15.0"))

        self._speech_chunks: list[bytes] = []
        self._pre_roll: list[bytes] = []
        self._is_speaking = False
        self._speech_start_ts: float = 0.0
        self._last_voice_ts: float = 0.0
        self._last_interim_ts: float = 0.0
        self._interim_busy = False
        self._transcribe_lock = asyncio.Lock()
        self._last_interim_text = ""

    async def start(self) -> None:
        # Warm up model in background thread so first utterance is snappy
        await asyncio.to_thread(_get_whisper_model)

    async def feed_audio(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        samples = np.frombuffer(pcm_bytes, dtype=np.int16)
        if samples.size == 0:
            return

        rms = float(np.sqrt(np.mean((samples.astype(np.float32) / 32768.0) ** 2)))
        now = time.monotonic()

        if rms >= self.rms_threshold:
            if not self._is_speaking:
                self._is_speaking = True
                self._speech_start_ts = now
                self._last_interim_ts = now
                # Prepend brief pre-roll for clean word starts
                self._speech_chunks = list(self._pre_roll[-2:])
                self._pre_roll.clear()
            self._speech_chunks.append(pcm_bytes)
            self._last_voice_ts = now
        else:
            if self._is_speaking:
                self._speech_chunks.append(pcm_bytes)
            else:
                self._pre_roll.append(pcm_bytes)
                if len(self._pre_roll) > 3:
                    self._pre_roll.pop(0)

        if not self._is_speaking:
            return

        total_bytes = sum(len(c) for c in self._speech_chunks)
        utterance_sec = total_bytes / (SAMPLE_RATE * BYTES_PER_SAMPLE)
        silence_sec = now - self._last_voice_ts

        if silence_sec >= self.silence_finalize_sec or utterance_sec >= self.max_utterance_sec:
            await self._finalize_utterance()
        elif (
            utterance_sec >= 0.65
            and (now - self._last_interim_ts) >= self.interim_interval_sec
            and not self._interim_busy
        ):
            self._last_interim_ts = now
            snapshot = b"".join(self._speech_chunks)
            asyncio.create_task(self._emit_interim(snapshot))

    async def _emit_interim(self, pcm_snapshot: bytes) -> None:
        if self._interim_busy:
            return
        self._interim_busy = True
        try:
            async with self._transcribe_lock:
                arr = np.frombuffer(pcm_snapshot, dtype=np.int16)
                text, lang, _ = await asyncio.to_thread(
                    _whisper_transcribe_pcm,
                    arr,
                    requested_language=self.language,
                    beam_size=1,
                    vad_filter=False,
                )
            if text and text != self._last_interim_text:
                self._last_interim_text = text
                await self.emit({
                    "type": "interim",
                    "text": text,
                    "language": lang,
                    "source": "whisper-local",
                })
        except Exception as exc:
            logger.debug("Interim whisper error: %s", exc)
        finally:
            self._interim_busy = False

    async def _finalize_utterance(self) -> None:
        if not self._speech_chunks:
            self._is_speaking = False
            return

        raw = b"".join(self._speech_chunks)
        self._speech_chunks = []
        self._is_speaking = False
        self._last_interim_text = ""

        duration_ms = int((len(raw) / (SAMPLE_RATE * BYTES_PER_SAMPLE)) * 1000)
        if duration_ms < 250:
            return

        async with self._transcribe_lock:
            arr = np.frombuffer(raw, dtype=np.int16)
            text, lang, conf = await asyncio.to_thread(
                _whisper_transcribe_pcm,
                arr,
                requested_language=self.language,
                beam_size=3,
                vad_filter=True,
            )

        if text:
            await self.emit({
                "type": "final",
                "text": text,
                "language": lang,
                "source": "whisper-local",
                "confidence": conf,
                "duration_ms": duration_ms,
            })

    async def flush(self) -> None:
        await self._finalize_utterance()


class GeminiLiveStreamingSession(BaseStreamingSession):
    """
    Real-time multilingual transcription using Google Gemini Live API (google-genai).
    Streams 16kHz PCM audio over a live bidirectional session and receives
    input audio transcriptions in real time.
    """

    def __init__(self, emit: EmitCallback, language: str = "hi-en") -> None:
        self.emit = emit
        self.language = language
        self._client = None
        self._ctx_manager = None
        self._session = None
        self._recv_task: Optional[asyncio.Task] = None
        self._transcript_buffer: list[str] = []
        self._closed = False
        self._start_ts = time.monotonic()

    async def start(self) -> None:
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is not configured in .env.")

        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=api_key)
        model_id = os.getenv("GEMINI_LIVE_MODEL", "gemini-2.5-flash-native-audio-preview-12-2025")

        lang_hint = {
            "hi-en": "Hindi and English (code-switched Hinglish or Devanagari + English)",
            "hi": "Hindi (Devanagari)",
            "en": "English",
        }.get(self.language, "Hindi and English")

        config = types.LiveConnectConfig(
            response_modalities=["TEXT"],
            input_audio_transcription=types.AudioTranscriptionConfig(),
            system_instruction=(
                f"You are a verbatim real-time speech-to-text transcriber for {lang_hint}. "
                "Listen to the user's audio and transcribe accurately without answering or adding commentary."
            ),
        )

        self._ctx_manager = self._client.aio.live.connect(model=model_id, config=config)
        self._session = await self._ctx_manager.__aenter__()
        self._recv_task = asyncio.create_task(self._receive_loop())

    async def _receive_loop(self) -> None:
        try:
            async for message in self._session.receive():
                if self._closed:
                    break
                server_content = getattr(message, "server_content", None)
                if not server_content:
                    continue

                input_tx = getattr(server_content, "input_transcription", None)
                if input_tx and getattr(input_tx, "text", None):
                    chunk = input_tx.text
                    self._transcript_buffer.append(chunk)
                    joined = "".join(self._transcript_buffer).strip()
                    await self.emit({
                        "type": "interim",
                        "text": joined,
                        "language": classify_language(joined, requested=self.language),
                        "source": "gemini-live",
                    })
                    if getattr(input_tx, "finished", False) and joined:
                        await self._emit_final_buffer()
                elif getattr(server_content, "turn_complete", False) and self._transcript_buffer:
                    await self._emit_final_buffer()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if not self._closed:
                logger.error("Gemini Live receive error: %s", exc)
                await self.emit({"type": "error", "message": f"Gemini Live error: {exc}"})

    async def _emit_final_buffer(self) -> None:
        text = "".join(self._transcript_buffer).strip()
        self._transcript_buffer.clear()
        if not text:
            return
        duration_ms = int((time.monotonic() - self._start_ts) * 1000)
        self._start_ts = time.monotonic()
        await self.emit({
            "type": "final",
            "text": text,
            "language": classify_language(text, requested=self.language),
            "source": "gemini-live",
            "duration_ms": duration_ms,
        })

    async def feed_audio(self, pcm_bytes: bytes) -> None:
        if not self._session or self._closed or not pcm_bytes:
            return
        from google.genai import types

        await self._session.send_realtime_input(
            audio=types.Blob(data=pcm_bytes, mime_type=f"audio/pcm;rate={SAMPLE_RATE}")
        )

    async def flush(self) -> None:
        if self._session and not self._closed:
            try:
                await self._session.send_realtime_input(audio_stream_end=True)
                await asyncio.sleep(0.35)
            except Exception:
                pass
        await self._emit_final_buffer()

    async def close(self) -> None:
        self._closed = True
        if self._recv_task:
            self._recv_task.cancel()
        if self._ctx_manager is not None:
            try:
                await self._ctx_manager.__aexit__(None, None, None)
            except Exception:
                pass


class DeepgramStreamingSession(BaseStreamingSession):
    """
    Real-time multilingual streaming STT using Deepgram Nova WebSocket API.
    """

    def __init__(self, emit: EmitCallback, language: str = "hi-en") -> None:
        self.emit = emit
        self.language = language
        self._ws = None
        self._recv_task: Optional[asyncio.Task] = None
        self._closed = False

    async def start(self) -> None:
        api_key = os.getenv("DEEPGRAM_API_KEY")
        if not api_key:
            raise RuntimeError("DEEPGRAM_API_KEY is not configured in .env.")

        import websockets

        dg_lang = "multi" if self.language == "hi-en" else self.language
        model = os.getenv("DEEPGRAM_STT_MODEL", "nova-2")
        url = (
            f"wss://api.deepgram.com/v1/listen"
            f"?model={model}&language={dg_lang}&encoding=linear16"
            f"&sample_rate={SAMPLE_RATE}&channels=1"
            f"&interim_results=true&punctuate=true&smart_format=true&endpointing=500"
        )
        self._ws = await websockets.connect(
            url,
            additional_headers={"Authorization": f"Token {api_key}"},
        )
        self._recv_task = asyncio.create_task(self._receive_loop())

    async def _receive_loop(self) -> None:
        try:
            async for raw_msg in self._ws:
                if self._closed:
                    break
                data = json.loads(raw_msg)
                if data.get("type") != "Results":
                    continue
                alt = (data.get("channel", {}).get("alternatives") or [{}])[0]
                transcript = (alt.get("transcript") or "").strip()
                if not transcript:
                    continue

                is_final = bool(data.get("is_final"))
                detected_langs = alt.get("languages") or []
                detected = detected_langs[0] if detected_langs else None
                lang = classify_language(transcript, detected=detected, requested=self.language)
                duration_ms = int(float(data.get("duration", 0)) * 1000) or None

                await self.emit({
                    "type": "final" if is_final else "interim",
                    "text": transcript,
                    "language": lang,
                    "source": "deepgram",
                    "confidence": alt.get("confidence"),
                    "duration_ms": duration_ms,
                })
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if not self._closed:
                logger.error("Deepgram streaming error: %s", exc)
                await self.emit({"type": "error", "message": f"Deepgram error: {exc}"})

    async def feed_audio(self, pcm_bytes: bytes) -> None:
        if self._ws and not self._closed and pcm_bytes:
            await self._ws.send(pcm_bytes)

    async def flush(self) -> None:
        if self._ws and not self._closed:
            try:
                await self._ws.send(json.dumps({"type": "Finalize"}))
                await asyncio.sleep(0.35)
            except Exception:
                pass

    async def close(self) -> None:
        self._closed = True
        if self._recv_task:
            self._recv_task.cancel()
        if self._ws:
            try:
                await self._ws.send(json.dumps({"type": "CloseStream"}))
                await self._ws.close()
            except Exception:
                pass


def create_streaming_session(
    engine: str,
    emit: EmitCallback,
    *,
    language: str = "hi-en",
) -> BaseStreamingSession:
    """Factory for creating a real-time STT session for the selected engine."""
    normalized = (engine or "whisper").strip().lower()
    if normalized == "whisper":
        if not is_whisper_installed():
            raise RuntimeError("faster-whisper is not installed.")
        return WhisperStreamingSession(emit, language=language)
    if normalized in {"gemini", "gemini_live", "gemini-live"}:
        if not is_genai_installed():
            raise RuntimeError("google-genai is not installed.")
        return GeminiLiveStreamingSession(emit, language=language)
    if normalized == "deepgram":
        return DeepgramStreamingSession(emit, language=language)
    raise ValueError(f"Unsupported STT engine: {engine}")


def _decode_audio_to_16k_float32(file_bytes: bytes) -> np.ndarray:
    """Decode WAV/MP3/WebM/OGG/M4A bytes into a 16kHz mono float32 NumPy array."""
    if file_bytes[:4] == b"RIFF" and file_bytes[8:12] == b"WAVE":
        with wave.open(io.BytesIO(file_bytes), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sampwidth == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
            arr = (arr - 128.0) / 128.0
        if channels > 1:
            arr = arr.reshape(-1, channels).mean(axis=1)
        if sr != SAMPLE_RATE and arr.size > 0:
            from scipy.signal import resample_poly
            arr = resample_poly(arr, SAMPLE_RATE, sr).astype(np.float32)
        return np.clip(arr, -1.0, 1.0).astype(np.float32)

    import av

    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
    chunks: list[np.ndarray] = []
    with av.open(io.BytesIO(file_bytes), mode="r") as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))
    if not chunks:
        return np.array([], dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


async def transcribe_audio_file(
    file_bytes: bytes,
    filename: str,
    *,
    engine: str = "whisper",
    language: str = "hi-en",
) -> dict[str, Any]:
    """Transcribe an uploaded audio file (.wav, .mp3, .webm, .m4a, etc.)."""
    _ = filename

    if engine == "deepgram" and os.getenv("DEEPGRAM_API_KEY"):
        import requests

        dg_lang = "multi" if language == "hi-en" else language
        model = os.getenv("DEEPGRAM_STT_MODEL", "nova-2")
        resp = await asyncio.to_thread(
            requests.post,
            f"https://api.deepgram.com/v1/listen?model={model}&language={dg_lang}&smart_format=true&punctuate=true",
            headers={"Authorization": f"Token {os.getenv('DEEPGRAM_API_KEY')}"},
            data=file_bytes,
            timeout=45,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Deepgram file transcription failed: {resp.text[:200]}")
        payload = resp.json()
        alt = payload["results"]["channels"][0]["alternatives"][0]
        text = (alt.get("transcript") or "").strip()
        return {
            "text": text,
            "language": classify_language(text, requested=language),
            "source": "upload",
            "confidence": alt.get("confidence"),
        }

    if not is_whisper_installed():
        raise RuntimeError("faster-whisper is required for local file transcription.")

    def _run_file_whisper() -> dict[str, Any]:
        model = _get_whisper_model()
        lang_arg = language if language in {"hi", "en"} else None
        initial_prompt = (
            "Namaste, aaj ka weather bahut accha hai. Let's discuss the project update in Hindi and English."
            if language == "hi-en"
            else None
        )
        audio_f32 = _decode_audio_to_16k_float32(file_bytes)
        if audio_f32.size == 0:
            return {"text": "", "language": language, "source": "upload", "duration_ms": 0}

        segments, info = model.transcribe(
            audio_f32,
            language=lang_arg,
            task="transcribe",
            beam_size=3,
            vad_filter=True,
            initial_prompt=initial_prompt,
        )
        text = " ".join((seg.text or "").strip() for seg in segments).strip()
        detected = getattr(info, "language", None)
        duration_ms = int((audio_f32.size / SAMPLE_RATE) * 1000) or None
        return {
            "text": text,
            "language": classify_language(text, detected=detected, requested=language),
            "source": "upload",
            "duration_ms": duration_ms,
        }

    return await asyncio.to_thread(_run_file_whisper)


def get_stt_status() -> dict[str, Any]:
    """Report available STT engines for /api/health."""
    return {
        "primary": "whisper" if is_whisper_installed() else "deepgram",
        "whisper_installed": is_whisper_installed(),
        "whisper_model": os.getenv("WHISPER_MODEL_SIZE", "small"),
        "gemini_installed": is_genai_installed(),
        "gemini_configured": bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
        "gemini_live_model": os.getenv("GEMINI_LIVE_MODEL", "gemini-2.5-flash-native-audio-preview-12-2025"),
        "deepgram_configured": bool(os.getenv("DEEPGRAM_API_KEY")),
    }
