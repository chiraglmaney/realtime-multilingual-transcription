# API Endpoints

## Real-Time Transcription
- `WS /ws/transcribe` — Streams live microphone audio chunks and returns multilingual transcription segments.

## Transcription History (CRUD)
- `GET /api/transcriptions` — Retrieve saved transcription records.
- `POST /api/transcriptions` — Save a new transcription entry.
- `PUT /api/transcriptions/{id}` — Update an existing transcription entry.
- `DELETE /api/transcriptions/{id}` — Delete a transcription entry.
