"""
Automated integration tests for Orbis Multilingual Speech-to-Text Studio.
Tests:
- Database CRUD & search/filter/stats
- Starlette Web UI & REST CRUD APIs & Exports
- Open-source Piper TTS (English & Hindi)
- Self-deployed faster-whisper STT (file upload + live WebSocket streaming)
- Upgraded LiveKit agent module importability
"""
from __future__ import annotations

import io
import os
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from starlette.testclient import TestClient

# Use an isolated temporary SQLite database for tests
_TMP_DB = Path(tempfile.gettempdir()) / "orbis_test_transcriptions.db"
if _TMP_DB.exists():
    _TMP_DB.unlink()
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB.as_posix()}"

import agent  # noqa: E402
import database  # noqa: E402
import web_app  # noqa: E402


def _wav_bytes_to_16k_pcm(wav_bytes: bytes) -> bytes:
    """Decode WAV bytes and resample to 16kHz mono int16 PCM for WebSocket streaming."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    if sr != 16000:
        arr = resample_poly(arr, 16000, sr)
    arr = np.clip(arr, -32768, 32767).astype(np.int16)
    return arr.tobytes()


class OrbisIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        database.init_db()
        cls.client = TestClient(web_app.app)

    @classmethod
    def tearDownClass(cls) -> None:
        database.engine.dispose()
        if _TMP_DB.exists():
            try:
                _TMP_DB.unlink()
            except OSError:
                pass

    def test_01_livekit_agent_imports(self) -> None:
        assistant = agent.VoiceAssistant()
        self.assertIn("Orbis", assistant.instructions)
        self.assertTrue(callable(agent.entrypoint))

    def test_02_homepage_and_health(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Orbis Multilingual STT Studio", resp.text)

        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        data = health.json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("stt", data)
        self.assertIn("tts", data)

    def test_03_crud_lifecycle_and_exports(self) -> None:
        # Create
        create_res = self.client.post(
            "/api/transcriptions",
            json={
                "title": "Hinglish Standup",
                "text": "नमस्ते team, aaj ka deployment 5 PM ko schedule hai.",
                "language": "hi-en",
                "source": "manual",
                "speaker": "chirag",
            },
        )
        self.assertEqual(create_res.status_code, 201)
        created = create_res.json()
        tid = created["id"]
        self.assertEqual(created["language"], "hi-en")

        # Read / Search
        list_res = self.client.get("/api/transcriptions", params={"q": "deployment", "language": "hi-en"})
        self.assertEqual(list_res.status_code, 200)
        items = list_res.json()["items"]
        self.assertTrue(any(item["id"] == tid for item in items))

        get_res = self.client.get(f"/api/transcriptions/{tid}")
        self.assertEqual(get_res.status_code, 200)
        self.assertEqual(get_res.json()["speaker"], "chirag")

        # Update
        upd_res = self.client.put(
            f"/api/transcriptions/{tid}",
            json={"text": "नमस्ते team, deployment 6 PM ko shift ho gaya hai.", "is_pinned": True},
        )
        self.assertEqual(upd_res.status_code, 200)
        self.assertTrue(upd_res.json()["is_pinned"])
        self.assertIn("6 PM", upd_res.json()["text"])

        # Export
        for fmt in ("json", "csv", "txt"):
            exp_res = self.client.get("/api/transcriptions/export", params={"format": fmt})
            self.assertEqual(exp_res.status_code, 200)
            self.assertIn("6 PM", exp_res.text)

        # Delete
        del_res = self.client.delete(f"/api/transcriptions/{tid}")
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(self.client.get(f"/api/transcriptions/{tid}").status_code, 404)

    def test_04_piper_tts_and_whisper_stt_end_to_end(self) -> None:
        # 1. Synthesize real audio using open-source Piper TTS
        tts_res = self.client.post(
            "/api/tts",
            json={
                "text": "Hello everyone, welcome to the real time speech to text system.",
                "language": "en",
                "provider": "piper",
            },
        )
        self.assertEqual(tts_res.status_code, 200)
        self.assertEqual(tts_res.headers.get("content-type"), "audio/wav")
        self.assertIn("piper:", tts_res.headers.get("X-TTS-Engine", ""))
        wav_bytes = tts_res.content
        self.assertGreater(len(wav_bytes), 4000)

        # 2. Transcribe that WAV via file upload endpoint (local faster-whisper)
        up_res = self.client.post(
            "/api/transcribe/file",
            data={"engine": "whisper", "language": "hi-en", "title": "Piper Roundtrip"},
            files={"file": ("sample.wav", wav_bytes, "audio/wav")},
        )
        self.assertEqual(up_res.status_code, 201)
        up_record = up_res.json()["record"]
        self.assertIn("speech", up_record["text"].lower())

        # 3. Stream 16kHz PCM audio over WebSocket /ws/transcribe?engine=whisper
        pcm_16k = _wav_bytes_to_16k_pcm(wav_bytes)
        silence_16k = bytes(16000 * 2)  # 1.0s silence to trigger endpointing
        events = []
        with self.client.websocket_connect("/ws/transcribe?engine=whisper&language=hi-en&auto_save=true") as ws:
            ready = ws.receive_json()
            self.assertEqual(ready["type"], "ready")

            chunk_size = 8192
            for idx in range(0, len(pcm_16k), chunk_size):
                ws.send_bytes(pcm_16k[idx : idx + chunk_size])
            for idx in range(0, len(silence_16k), chunk_size):
                ws.send_bytes(silence_16k[idx : idx + chunk_size])

            ws.send_json({"type": "stop"})
            while True:
                try:
                    msg = ws.receive_json()
                    events.append(msg)
                    if msg.get("type") == "final":
                        break
                except Exception:
                    break

        final_events = [e for e in events if e.get("type") == "final"]
        self.assertTrue(len(final_events) >= 1, f"Expected final event, got: {events}")
        self.assertTrue(final_events[0].get("saved"))
        self.assertIn("welcome", final_events[0]["text"].lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
