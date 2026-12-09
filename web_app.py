"""
Web Application & REST/WebSocket API for Real-Time Multilingual Speech-to-Text.

Serves:
- Interactive Dashboard UI (/)
- Real-Time WebSocket Transcription (/ws/transcribe)
- Full CRUD REST API for Transcription History (/api/transcriptions)
- Audio File Upload Transcription (/api/transcribe/file)
- Open-Source Piper TTS Endpoint (/api/tts)
- LiveKit Room Token Endpoint (/api/livekit/token)
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.templating import Jinja2Templates
from starlette.websockets import WebSocket, WebSocketDisconnect

from database import (
    bulk_delete_transcriptions,
    create_transcription,
    delete_transcription,
    get_stats,
    get_transcription,
    init_db,
    list_transcriptions,
    update_transcription,
)
from stt_service import create_streaming_session, get_stt_status, transcribe_audio_file
from tts_service import get_tts_status, synthesize_speech

load_dotenv()

logger = logging.getLogger("web-app")
BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


async def homepage(request: Request) -> Response:
    return templates.TemplateResponse(request, "index.html")


async def health(request: Request) -> JSONResponse:
    stats = await asyncio.to_thread(get_stats)
    lk_url = os.getenv("LIVEKIT_URL", "")
    lk_configured = bool(lk_url and os.getenv("LIVEKIT_API_KEY") and os.getenv("LIVEKIT_API_SECRET"))
    return JSONResponse(
        {
            "status": "ok",
            "stt": get_stt_status(),
            "tts": get_tts_status(),
            "livekit": {
                "configured": lk_configured,
                "url": lk_url,
            },
            "stats": stats,
        }
    )


async def list_transcriptions_endpoint(request: Request) -> JSONResponse:
    params = request.query_params
    q = params.get("q")
    language = params.get("language")
    source = params.get("source")
    session_id = params.get("session_id")
    pinned_only = params.get("pinned_only", "false").lower() == "true"
    limit = int(params.get("limit", "100"))
    offset = int(params.get("offset", "0"))

    items, total = await asyncio.to_thread(
        list_transcriptions,
        q=q,
        language=language,
        source=source,
        session_id=session_id,
        pinned_only=pinned_only,
        limit=limit,
        offset=offset,
    )
    stats = await asyncio.to_thread(get_stats)
    return JSONResponse({"items": items, "total": total, "stats": stats})


async def create_transcription_endpoint(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"detail": "Invalid JSON body."}, status_code=400)

    try:
        record = await asyncio.to_thread(
            create_transcription,
            body.get("text", ""),
            session_id=body.get("session_id") or f"manual-{uuid.uuid4().hex[:6]}",
            title=body.get("title"),
            language=body.get("language", "hi-en"),
            source=body.get("source", "manual"),
            speaker=body.get("speaker", "user"),
            confidence=body.get("confidence"),
            duration_ms=body.get("duration_ms"),
            is_pinned=bool(body.get("is_pinned", False)),
        )
        return JSONResponse(record, status_code=201)
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)


async def get_transcription_endpoint(request: Request) -> JSONResponse:
    tid = int(request.path_params["id"])
    record = await asyncio.to_thread(get_transcription, tid)
    if not record:
        return JSONResponse({"detail": "Transcription not found."}, status_code=404)
    return JSONResponse(record)


async def update_transcription_endpoint(request: Request) -> JSONResponse:
    tid = int(request.path_params["id"])
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"detail": "Invalid JSON body."}, status_code=400)

    try:
        record = await asyncio.to_thread(
            update_transcription,
            tid,
            text=body.get("text"),
            title=body.get("title"),
            language=body.get("language"),
            speaker=body.get("speaker"),
            is_pinned=body.get("is_pinned"),
        )
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    if not record:
        return JSONResponse({"detail": "Transcription not found."}, status_code=404)
    return JSONResponse(record)


async def delete_transcription_endpoint(request: Request) -> JSONResponse:
    tid = int(request.path_params["id"])
    deleted = await asyncio.to_thread(delete_transcription, tid)
    if not deleted:
        return JSONResponse({"detail": "Transcription not found."}, status_code=404)
    return JSONResponse({"deleted": True, "id": tid})


async def bulk_delete_endpoint(request: Request) -> JSONResponse:
    session_id = request.query_params.get("session_id")
    ids = None
    try:
        body = await request.json()
        if isinstance(body, dict):
            ids = body.get("ids")
            session_id = session_id or body.get("session_id")
    except Exception:
        pass

    count = await asyncio.to_thread(bulk_delete_transcriptions, ids=ids, session_id=session_id)
    return JSONResponse({"deleted_count": count})


async def export_transcriptions_endpoint(request: Request) -> Response:
    params = request.query_params
    fmt = params.get("format", "json").lower()
    items, _ = await asyncio.to_thread(
        list_transcriptions,
        q=params.get("q"),
        language=params.get("language"),
        source=params.get("source"),
        session_id=params.get("session_id"),
        limit=500,
    )

    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.DictWriter(
            buf,
            fieldnames=["id", "session_id", "title", "language", "source", "speaker", "text", "created_at"],
        )
        writer.writeheader()
        for row in items:
            writer.writerow({k: row.get(k, "") for k in writer.fieldnames})
        return Response(
            buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="transcriptions.csv"'},
        )

    if fmt == "txt":
        lines = [
            f"[{row.get('created_at', '')}] ({row.get('language', '')} | {row.get('source', '')}) "
            f"{row.get('title', '')}: {row.get('text', '')}"
            for row in items
        ]
        return Response(
            "\n".join(lines),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="transcriptions.txt"'},
        )

    return Response(
        json.dumps(items, ensure_ascii=False, indent=2),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="transcriptions.json"'},
    )


async def transcribe_file_endpoint(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None:
        return JSONResponse({"detail": "No audio file provided."}, status_code=400)

    try:
        file_bytes = await upload.read()
    finally:
        await upload.close()
    if not file_bytes:
        return JSONResponse({"detail": "Uploaded audio file is empty."}, status_code=400)

    engine = str(form.get("engine") or "whisper")
    language = str(form.get("language") or "hi-en")
    title = str(form.get("title") or getattr(upload, "filename", "Uploaded Audio"))
    session_id = str(form.get("session_id") or f"upload-{uuid.uuid4().hex[:6]}")

    try:
        result = await transcribe_audio_file(
            file_bytes,
            getattr(upload, "filename", "audio.wav"),
            engine=engine,
            language=language,
        )
        if not result.get("text"):
            return JSONResponse({"detail": "No speech detected in the uploaded audio."}, status_code=422)

        record = await asyncio.to_thread(
            create_transcription,
            result["text"],
            session_id=session_id,
            title=title,
            language=result.get("language", language),
            source=result.get("source", "upload"),
            confidence=result.get("confidence"),
            duration_ms=result.get("duration_ms"),
        )
        return JSONResponse({"record": record}, status_code=201)
    except Exception as exc:
        logger.exception("File transcription error")
        return JSONResponse({"detail": str(exc)}, status_code=500)


async def tts_endpoint(request: Request) -> Response:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"detail": "Invalid JSON body."}, status_code=400)

    text = (body.get("text") or "").strip()
    language = body.get("language", "auto")
    provider = body.get("provider", "auto")

    try:
        audio_bytes, mime_type, engine_used = await asyncio.to_thread(
            synthesize_speech,
            text,
            language=language,
            provider=provider,
        )
        return Response(
            audio_bytes,
            media_type=mime_type,
            headers={"X-TTS-Engine": engine_used},
        )
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"detail": str(exc)}, status_code=503)


async def livekit_token_endpoint(request: Request) -> JSONResponse:
    url = os.getenv("LIVEKIT_URL", "")
    api_key = os.getenv("LIVEKIT_API_KEY", "")
    api_secret = os.getenv("LIVEKIT_API_SECRET", "")
    room = request.query_params.get("room", "orbis-multilingual-room")
    identity = request.query_params.get("identity", f"user-{uuid.uuid4().hex[:6]}")

    if not (url and api_key and api_secret):
        return JSONResponse(
            {
                "configured": False,
                "detail": "LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET must be set in .env",
            },
            status_code=200,
        )

    try:
        from livekit import api

        token = (
            api.AccessToken(api_key, api_secret)
            .with_identity(identity)
            .with_grants(api.VideoGrants(room_join=True, room=room))
            .to_jwt()
        )
        return JSONResponse(
            {
                "configured": True,
                "url": url,
                "room": room,
                "identity": identity,
                "token": token,
            }
        )
    except Exception as exc:
        return JSONResponse({"configured": False, "detail": str(exc)}, status_code=500)


async def ws_transcribe(websocket: WebSocket) -> None:
    await websocket.accept()
    params = websocket.query_params
    engine = params.get("engine", "whisper")
    language = params.get("language", "hi-en")
    session_id = params.get("session_id") or f"sess-{uuid.uuid4().hex[:8]}"
    title = params.get("title") or None
    auto_save = params.get("auto_save", "true").lower() == "true"

    async def emit(payload: dict[str, Any]) -> None:
        if payload.get("type") == "final" and auto_save and (payload.get("text") or "").strip():
            try:
                record = await asyncio.to_thread(
                    create_transcription,
                    payload["text"],
                    session_id=session_id,
                    title=title,
                    language=payload.get("language", language),
                    source=payload.get("source", engine),
                    confidence=payload.get("confidence"),
                    duration_ms=payload.get("duration_ms"),
                )
                payload["saved"] = True
                payload["record"] = record
            except Exception as exc:
                logger.error("Failed to save transcription: %s", exc)
                payload["saved"] = False
        await websocket.send_text(json.dumps(payload, ensure_ascii=False))

    session = None
    try:
        session = create_streaming_session(engine, emit, language=language)
        await session.start()
        await websocket.send_text(
            json.dumps({"type": "ready", "engine": engine, "language": language, "session_id": session_id})
        )

        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if "bytes" in message and message["bytes"] is not None:
                await session.feed_audio(message["bytes"])
            elif "text" in message and message["text"] is not None:
                try:
                    ctrl = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue
                if ctrl.get("type") == "stop":
                    await session.flush()
                    break
    except WebSocketDisconnect:
        if session is not None:
            await session.flush()
    except Exception as exc:
        logger.exception("WebSocket transcription error")
        try:
            await websocket.send_text(json.dumps({"type": "error", "message": str(exc)}))
        except Exception:
            pass
    finally:
        if session is not None:
            await session.close()


@asynccontextmanager
async def lifespan(app: Starlette):
    init_db()
    logger.info("Database initialized and Orbis STT Studio web server ready.")
    yield


routes = [
    Route("/", homepage, methods=["GET"]),
    Route("/api/health", health, methods=["GET"]),
    Route("/api/transcriptions", list_transcriptions_endpoint, methods=["GET"]),
    Route("/api/transcriptions", create_transcription_endpoint, methods=["POST"]),
    Route("/api/transcriptions", bulk_delete_endpoint, methods=["DELETE"]),
    Route("/api/transcriptions/export", export_transcriptions_endpoint, methods=["GET"]),
    Route("/api/transcriptions/{id:int}", get_transcription_endpoint, methods=["GET"]),
    Route("/api/transcriptions/{id:int}", update_transcription_endpoint, methods=["PUT", "PATCH"]),
    Route("/api/transcriptions/{id:int}", delete_transcription_endpoint, methods=["DELETE"]),
    Route("/api/transcribe/file", transcribe_file_endpoint, methods=["POST"]),
    Route("/api/tts", tts_endpoint, methods=["POST"]),
    Route("/api/livekit/token", livekit_token_endpoint, methods=["GET"]),
    WebSocketRoute("/ws/transcribe", ws_transcribe),
    Mount("/static", app=StaticFiles(directory=str(BASE_DIR / "static")), name="static"),
]

app = Starlette(debug=False, routes=routes, lifespan=lifespan)
