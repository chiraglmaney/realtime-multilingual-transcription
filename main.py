"""
Orbis Multilingual Speech-to-Text & LiveKit Voice Assistant Entrypoint.

Usage:
  python main.py              -> Starts the Web Application Dashboard (http://localhost:8000)
  python main.py web          -> Starts the Web Application Dashboard
  python main.py agent dev    -> Starts the LiveKit Voice Assistant Agent in dev mode
  python main.py agent start  -> Starts the LiveKit Voice Assistant Agent in production mode
"""
import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


def run_web() -> None:
    import uvicorn

    host = os.environ.get("WEB_HOST", "0.0.0.0")
    port = int(os.environ.get("PORT") or os.environ.get("WEB_PORT") or 8000)
    print("=" * 60)
    print("Orbis Multilingual Speech-to-Text Studio")
    print(f"Dashboard URL : http://{host}:{port}")
    print("STT Engines   : Self-Deployed Whisper | Gemini Live | Deepgram")
    print("TTS Engine    : Open-Source Piper (preferred) + Deepgram fallback")
    print("=" * 60)
    uvicorn.run(
        "web_app:app",
        host=host,
        port=port,
        reload=False,
        proxy_headers=True,
        forwarded_allow_ips="*",
    )


def run_agent(agent_args: list[str]) -> None:
    from livekit.agents import WorkerOptions, cli
    from agent import entrypoint

    sys.argv = [sys.argv[0], *(agent_args or ["dev"])]
    print("=" * 60)
    print("Starting LiveKit Multilingual Voice Assistant ('Orbis')")
    print("Powered by: LiveKit + Multilingual STT + Google Gemini + DB Sync")
    print("=" * 60)
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0].lower() == "agent":
        run_agent(args[1:])
    elif args and args[0].lower() in {"dev", "start", "console", "connect"}:
        run_agent(args)
    else:
        run_web()
