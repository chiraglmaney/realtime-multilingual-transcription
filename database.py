"""
Database layer for storing and managing multilingual speech-to-text transcriptions.
Uses SQLAlchemy with SQLite by default (configurable via DATABASE_URL).
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    func,
    or_,
)
from sqlalchemy.orm import declarative_base, sessionmaker

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "transcriptions.db"

_raw_db_url = os.getenv("DATABASE_URL")
if _raw_db_url and _raw_db_url.startswith("postgres://"):
    _raw_db_url = _raw_db_url.replace("postgres://", "postgresql://", 1)

DATABASE_URL = _raw_db_url or f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"

_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(
    DATABASE_URL,
    connect_args=_connect_args,
    pool_pre_ping=True,
    future=True,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Transcription(Base):
    """ORM model representing a single transcribed utterance or session note."""

    __tablename__ = "transcriptions"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    session_id = Column(String(64), index=True, nullable=False, default="default")
    title = Column(String(200), nullable=False, default="Live Transcription")
    text = Column(Text, nullable=False)
    language = Column(String(32), index=True, nullable=False, default="hi-en")
    source = Column(String(48), index=True, nullable=False, default="whisper-local")
    speaker = Column(String(64), nullable=False, default="user")
    confidence = Column(Float, nullable=True)
    duration_ms = Column(Integer, nullable=True)
    is_pinned = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utc_now)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "title": self.title,
            "text": self.text,
            "language": self.language,
            "source": self.source,
            "speaker": self.speaker,
            "confidence": self.confidence,
            "duration_ms": self.duration_ms,
            "is_pinned": bool(self.is_pinned),
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


def init_db() -> None:
    """Create database tables if they do not exist."""
    Base.metadata.create_all(bind=engine)


def create_transcription(
    text: str,
    *,
    session_id: str = "default",
    title: Optional[str] = None,
    language: str = "hi-en",
    source: str = "whisper-local",
    speaker: str = "user",
    confidence: Optional[float] = None,
    duration_ms: Optional[int] = None,
    is_pinned: bool = False,
) -> dict[str, Any]:
    """Insert a new transcription record and return its dictionary representation."""
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Transcription text cannot be empty.")

    init_db()
    resolved_title = (title or "").strip() or _derive_title(clean_text)
    now = _utc_now()

    with SessionLocal() as db:
        record = Transcription(
            session_id=(session_id or "default").strip()[:64],
            title=resolved_title[:200],
            text=clean_text,
            language=(language or "hi-en").strip()[:32],
            source=(source or "whisper-local").strip()[:48],
            speaker=(speaker or "user").strip()[:64],
            confidence=confidence,
            duration_ms=duration_ms,
            is_pinned=bool(is_pinned),
            created_at=now,
            updated_at=now,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record.to_dict()


def _derive_title(text: str, max_len: int = 52) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 1].rstrip() + "…"


def list_transcriptions(
    *,
    q: Optional[str] = None,
    language: Optional[str] = None,
    source: Optional[str] = None,
    session_id: Optional[str] = None,
    pinned_only: bool = False,
    limit: int = 100,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Query transcriptions with optional search, filters, and pagination."""
    init_db()
    with SessionLocal() as db:
        query = db.query(Transcription)

        if q and q.strip():
            pattern = f"%{q.strip()}%"
            query = query.filter(
                or_(
                    Transcription.text.ilike(pattern),
                    Transcription.title.ilike(pattern),
                    Transcription.speaker.ilike(pattern),
                )
            )
        if language and language != "all":
            query = query.filter(Transcription.language == language)
        if source and source != "all":
            query = query.filter(Transcription.source == source)
        if session_id and session_id != "all":
            query = query.filter(Transcription.session_id == session_id)
        if pinned_only:
            query = query.filter(Transcription.is_pinned.is_(True))

        total = query.count()
        rows = (
            query.order_by(Transcription.is_pinned.desc(), Transcription.created_at.desc(), Transcription.id.desc())
            .offset(max(0, offset))
            .limit(max(1, min(limit, 500)))
            .all()
        )
        return [row.to_dict() for row in rows], total


def get_transcription(transcription_id: int) -> Optional[dict[str, Any]]:
    """Fetch a single transcription by ID."""
    init_db()
    with SessionLocal() as db:
        row = db.get(Transcription, transcription_id)
        return row.to_dict() if row else None


def update_transcription(
    transcription_id: int,
    *,
    text: Optional[str] = None,
    title: Optional[str] = None,
    language: Optional[str] = None,
    speaker: Optional[str] = None,
    is_pinned: Optional[bool] = None,
) -> Optional[dict[str, Any]]:
    """Update mutable fields of an existing transcription record."""
    init_db()
    with SessionLocal() as db:
        row = db.get(Transcription, transcription_id)
        if not row:
            return None

        if text is not None:
            clean_text = text.strip()
            if not clean_text:
                raise ValueError("Transcription text cannot be empty.")
            row.text = clean_text
        if title is not None:
            clean_title = title.strip()
            row.title = clean_title[:200] if clean_title else _derive_title(row.text)
        if language is not None and language.strip():
            row.language = language.strip()[:32]
        if speaker is not None and speaker.strip():
            row.speaker = speaker.strip()[:64]
        if is_pinned is not None:
            row.is_pinned = bool(is_pinned)

        row.updated_at = _utc_now()
        db.commit()
        db.refresh(row)
        return row.to_dict()


def delete_transcription(transcription_id: int) -> bool:
    """Delete a transcription by ID. Returns True if a row was deleted."""
    init_db()
    with SessionLocal() as db:
        row = db.get(Transcription, transcription_id)
        if not row:
            return False
        db.delete(row)
        db.commit()
        return True


def bulk_delete_transcriptions(
    *,
    ids: Optional[list[int]] = None,
    session_id: Optional[str] = None,
) -> int:
    """Delete multiple transcriptions by ID list or session_id. Returns deleted count."""
    init_db()
    with SessionLocal() as db:
        query = db.query(Transcription)
        if ids:
            query = query.filter(Transcription.id.in_(ids))
        elif session_id:
            query = query.filter(Transcription.session_id == session_id)
        else:
            return 0
        deleted = query.delete(synchronize_session=False)
        db.commit()
        return int(deleted)


def get_stats() -> dict[str, Any]:
    """Return aggregate statistics for the dashboard."""
    init_db()
    with SessionLocal() as db:
        total = db.query(func.count(Transcription.id)).scalar() or 0
        pinned = (
            db.query(func.count(Transcription.id))
            .filter(Transcription.is_pinned.is_(True))
            .scalar()
            or 0
        )
        sessions = db.query(func.count(func.distinct(Transcription.session_id))).scalar() or 0
        lang_rows = (
            db.query(Transcription.language, func.count(Transcription.id))
            .group_by(Transcription.language)
            .all()
        )
        source_rows = (
            db.query(Transcription.source, func.count(Transcription.id))
            .group_by(Transcription.source)
            .all()
        )
        return {
            "total": int(total),
            "pinned": int(pinned),
            "sessions": int(sessions),
            "languages": {lang: int(cnt) for lang, cnt in lang_rows},
            "sources": {src: int(cnt) for src, cnt in source_rows},
        }
