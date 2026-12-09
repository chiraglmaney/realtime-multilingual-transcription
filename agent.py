"""
LiveKit Multilingual Voice Assistant Agent ('Orbis').

Upgraded from the original English-only LiveKit agent to:
- Transcribe and converse fluently in multilingual Hindi, English, and Hinglish.
- Persist real-time user and assistant transcriptions to the shared SQLAlchemy database.
- Broadcast live transcription events to LiveKit room participants.
"""
import asyncio
import json
import logging
import os

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentSession
from livekit.plugins import deepgram, google, silero

from database import create_transcription, init_db
from stt_service import classify_language

load_dotenv()

logger = logging.getLogger("voice-assistant")
logger.setLevel(logging.INFO)


class VoiceAssistant(Agent):
    """Multilingual Voice Assistant powered by Google Gemini."""

    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are Orbis, a helpful multilingual voice assistant powered by Google Gemini. "
                "Your name is Orbis. "
                "Users may speak to you in Hindi, English, or code-switched Hinglish (Hindi + English). "
                "Understand both languages seamlessly and respond naturally in the same language or mix "
                "the user used. Keep responses concise, conversational, and clear for voice interaction."
            )
        )


def _save_turn_sync(
    *,
    room_name: str,
    text: str,
    speaker: str,
    detected_lang: str | None = None,
) -> None:
    """Persist a LiveKit voice turn into the shared transcriptions database."""
    clean = (text or "").strip()
    if not clean:
        return
    lang = classify_language(clean, detected=detected_lang, requested="hi-en")
    create_transcription(
        clean,
        session_id=f"livekit-{room_name}",
        title=f"LiveKit Room: {room_name}",
        language=lang,
        source="livekit-agent",
        speaker=speaker,
    )


async def entrypoint(ctx: agents.JobContext) -> None:
    """Main entry point for the multilingual LiveKit voice assistant agent."""
    init_db()
    room_name = ctx.room.name or "default-room"
    logger.info("Connecting to LiveKit room: %s", room_name)
    await ctx.connect()

    stt_model = os.getenv("DEEPGRAM_STT_MODEL", "nova-3")
    llm_model = os.getenv("GEMINI_LLM_MODEL", "gemini-2.0-flash-001")
    tts_model = os.getenv("DEEPGRAM_TTS_MODEL", "aura-asteria-en")

    session = AgentSession(
        stt=deepgram.STT(
            model=stt_model,
            language="multi",
            interim_results=True,
            punctuate=True,
            smart_format=True,
        ),
        llm=google.LLM(model=llm_model),
        tts=deepgram.TTS(
            model=tts_model,
            encoding="linear16",
            sample_rate=24000,
        ),
        vad=silero.VAD.load(),
    )

    async def _publish_transcript(payload: dict) -> None:
        try:
            await ctx.room.local_participant.publish_data(
                json.dumps(payload).encode("utf-8"),
                reliable=True,
            )
        except Exception as exc:
            logger.debug("Data publish skipped: %s", exc)

    @session.on("user_input_transcribed")
    def on_user_input_transcribed(ev) -> None:
        transcript = (getattr(ev, "transcript", "") or "").strip()
        if not transcript:
            return
        is_final = bool(getattr(ev, "is_final", False))
        detected_lang = getattr(ev, "language", None)

        asyncio.create_task(
            _publish_transcript({
                "type": "final" if is_final else "interim",
                "speaker": "user",
                "text": transcript,
                "language": classify_language(transcript, detected=detected_lang, requested="hi-en"),
            })
        )

        if is_final:
            logger.info("User transcript saved [%s]: %s", room_name, transcript)
            asyncio.create_task(
                asyncio.to_thread(
                    _save_turn_sync,
                    room_name=room_name,
                    text=transcript,
                    speaker="user",
                    detected_lang=detected_lang,
                )
            )

    @session.on("conversation_item_added")
    def on_conversation_item_added(ev) -> None:
        item = getattr(ev, "item", None)
        if not item:
            return
        role = getattr(item, "role", None)
        if role != "assistant":
            return
        text_content = getattr(item, "text_content", None)
        if callable(text_content):
            text_content = text_content()
        if not text_content:
            content = getattr(item, "content", None)
            if isinstance(content, list):
                text_content = " ".join(str(c) for c in content if isinstance(c, str))
            elif isinstance(content, str):
                text_content = content

        clean_reply = (text_content or "").strip()
        if clean_reply:
            asyncio.create_task(
                asyncio.to_thread(
                    _save_turn_sync,
                    room_name=room_name,
                    text=clean_reply,
                    speaker="assistant",
                )
            )

    await session.start(
        room=ctx.room,
        agent=VoiceAssistant(),
    )
    logger.info("Multilingual voice assistant session started successfully!")

    await session.generate_reply(
        instructions=(
            "Greet the user warmly in a brief 1-2 sentence bilingual (English + Hindi) welcome "
            "and introduce yourself as Orbis."
        )
    )


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
