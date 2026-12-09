"""
Text-to-Speech (TTS) Service.
Primary: Open-source offline Piper TTS (preferred).
Fallback: Deepgram Aura TTS (using DEEPGRAM_API_KEY if configured).
"""
from __future__ import annotations

import io
import logging
import os
import re
import threading
import wave
from pathlib import Path
from typing import Optional

import requests

logger = logging.getLogger("tts-service")

BASE_DIR = Path(__file__).resolve().parent
PIPER_MODELS_DIR = BASE_DIR / "models" / "piper"

DEFAULT_EN_VOICE = os.getenv("PIPER_EN_VOICE", "en_US-lessac-medium")
DEFAULT_HI_VOICE = os.getenv("PIPER_HI_VOICE", "hi_IN-pratham-medium")

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_voice_lock = threading.Lock()
_loaded_voices: dict[str, object] = {}


def detect_tts_language(text: str, requested_lang: str = "auto") -> str:
    """Choose between Hindi ('hi') and English ('en') voice based on script/hint."""
    if requested_lang in {"hi", "en"}:
        return requested_lang
    if _DEVANAGARI_RE.search(text or ""):
        return "hi"
    return "en"


def _is_piper_installed() -> bool:
    try:
        import piper_tts  # noqa: F401
        return True
    except ImportError:
        try:
            import piper  # noqa: F401
            return True
        except ImportError:
            return False


def _ensure_piper_voice(voice_name: str) -> Path:
    """Ensure the requested Piper ONNX model and config exist locally, downloading if needed."""
    PIPER_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = PIPER_MODELS_DIR / f"{voice_name}.onnx"
    json_path = PIPER_MODELS_DIR / f"{voice_name}.onnx.json"

    if onnx_path.exists() and json_path.exists():
        return onnx_path

    # Download using piper_tts.download_voices
    try:
        from piper_tts.download_voices import download_voice
    except ImportError:
        from piper.download_voices import download_voice

    logger.info("Downloading open-source Piper voice model: %s", voice_name)
    download_voice(voice_name, PIPER_MODELS_DIR)
    if not onnx_path.exists():
        raise FileNotFoundError(f"Piper model not found after download: {onnx_path}")
    return onnx_path


def _get_piper_voice(voice_name: str):
    with _voice_lock:
        if voice_name not in _loaded_voices:
            try:
                from piper_tts import PiperVoice
            except ImportError:
                from piper import PiperVoice

            model_path = _ensure_piper_voice(voice_name)
            _loaded_voices[voice_name] = PiperVoice.load(str(model_path))
        return _loaded_voices[voice_name]


def synthesize_piper(text: str, language: str = "auto") -> tuple[bytes, str, str]:
    """Synthesize speech locally using open-source Piper TTS. Returns (audio_bytes, mime_type, engine)."""
    lang = detect_tts_language(text, language)
    voice_name = DEFAULT_HI_VOICE if lang == "hi" else DEFAULT_EN_VOICE

    try:
        voice = _get_piper_voice(voice_name)
    except Exception as exc:
        if lang == "hi" and voice_name != DEFAULT_EN_VOICE:
            logger.warning("Hindi Piper voice '%s' unavailable (%s); falling back to '%s'", voice_name, exc, DEFAULT_EN_VOICE)
            voice_name = DEFAULT_EN_VOICE
            voice = _get_piper_voice(voice_name)
        else:
            raise

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    return buf.getvalue(), "audio/wav", f"piper:{voice_name}"


def synthesize_deepgram(text: str) -> tuple[bytes, str, str]:
    """Synthesize speech using Deepgram Aura API as 3rd-party fallback."""
    api_key = os.getenv("DEEPGRAM_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPGRAM_API_KEY is not configured.")

    model = os.getenv("DEEPGRAM_TTS_MODEL", "aura-asteria-en")
    resp = requests.post(
        f"https://api.deepgram.com/v1/speak?model={model}",
        headers={
            "Authorization": f"Token {api_key}",
            "Content-Type": "application/json",
        },
        json={"text": text},
        timeout=25,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Deepgram TTS failed ({resp.status_code}): {resp.text[:200]}")
    return resp.content, "audio/mpeg", f"deepgram:{model}"


def synthesize_speech(
    text: str,
    *,
    language: str = "auto",
    provider: str = "auto",
) -> tuple[bytes, str, str]:
    """
    Synthesize text to audio bytes.
    provider='auto' prefers open-source Piper TTS, falling back to Deepgram if configured.
    """
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Text for TTS cannot be empty.")

    if provider == "deepgram":
        return synthesize_deepgram(clean_text)

    if provider in {"auto", "piper"}:
        if _is_piper_installed():
            try:
                return synthesize_piper(clean_text, language=language)
            except Exception as exc:
                logger.warning("Piper TTS failed (%s)", exc)
                if provider == "piper":
                    raise
        elif provider == "piper":
            raise RuntimeError("piper-tts is not installed.")

    if os.getenv("DEEPGRAM_API_KEY"):
        return synthesize_deepgram(clean_text)

    raise RuntimeError("No server TTS engine available. Install piper-tts or configure DEEPGRAM_API_KEY.")


def get_tts_status() -> dict[str, object]:
    """Report available TTS capabilities for /api/health."""
    piper_ready = _is_piper_installed()
    deepgram_ready = bool(os.getenv("DEEPGRAM_API_KEY"))
    return {
        "primary": "piper-open-source" if piper_ready else ("deepgram" if deepgram_ready else "browser"),
        "piper_installed": piper_ready,
        "piper_en_voice": DEFAULT_EN_VOICE,
        "piper_hi_voice": DEFAULT_HI_VOICE,
        "deepgram_configured": deepgram_ready,
        "browser_fallback": True,
    }
