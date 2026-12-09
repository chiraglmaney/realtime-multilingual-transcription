# Orbis — Real-Time Multilingual Speech-to-Text & LiveKit Voice Assistant

A full-stack real-time **Multilingual Speech-to-Text (Hindi + English / Hinglish)** web application, transcription history dashboard with **full CRUD**, **open-source offline TTS (Piper)**, and an upgraded **LiveKit Voice Assistant** (`agent.py`).

## Key Capabilities

1. **Real-Time Multilingual Streaming STT (`/ws/transcribe`)**
   - **Self-Deployed Open-Source Whisper (`faster-whisper`)**: Local streaming VAD + sliding-window interim transcripts + final utterance saving, supporting Hindi, English, and Hinglish code-switching.
   - **Google Gemini Live API (`google-genai`)**: Bidirectional live audio transcription via `GOOGLE_API_KEY`.
   - **Deepgram Multilingual (`nova-2` / `nova-3`)**: Streaming WebSocket fallback via `DEEPGRAM_API_KEY`.
2. **Database & CRUD Dashboard (`database.py` + `web_app.py`)**
   - SQLAlchemy (`transcriptions.db` SQLite by default, or `DATABASE_URL` for PostgreSQL/MySQL).
   - Search, filter by language/source/pinned, inline edit, pin/unpin, delete, bulk delete, and export (`.txt`, `.csv`, `.json`).
3. **Open-Source Text-to-Speech (`tts_service.py`)**
   - Uses offline **Piper TTS** (`piper-tts`) as the primary open-source voice engine, with Deepgram Aura and browser SpeechSynthesis fallbacks.
4. **LiveKit Voice Assistant (`agent.py`)**
   - Upgraded for multilingual (`language="multi"`) Hindi/English voice interaction and automatic persistence of conversation transcripts to `transcriptions.db`.

## Running the Project

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the Web Application Dashboard (http://127.0.0.1:8000)
python main.py

# 3. (Optional) Start the LiveKit Voice Assistant worker
python main.py agent dev
```

## Environment Variables (`.env`)

- `GOOGLE_API_KEY` — Required only if using the Gemini Live STT engine or LiveKit Google LLM.
- `DEEPGRAM_API_KEY` — Required only if using Deepgram STT/TTS.
- `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` — Required for the LiveKit Voice Agent and room token endpoint.
- `WHISPER_MODEL_SIZE` — Optional (`tiny`, `base`, `small` [default], `medium`).
- `DATABASE_URL` — Optional SQLAlchemy connection string (defaults to `sqlite:///./transcriptions.db`).
