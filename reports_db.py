"""Отчёты оператора — PostgreSQL + SQLAlchemy (DATABASE_URL)."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import DateTime, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://videoassistant:videoassistant@db:5432/reports",
)


class Base(DeclarativeBase):
    pass


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    organization: Mapped[str | None] = mapped_column(String(255))
    camera_id: Mapped[str | None] = mapped_column(String(64), index=True)
    camera_name: Mapped[str | None] = mapped_column(String(255))
    media_id: Mapped[str | None] = mapped_column(String(64))
    media_url: Mapped[str | None] = mapped_column(Text)
    event: Mapped[str | None] = mapped_column(String(64))
    label: Mapped[str | None] = mapped_column(String(255))
    address: Mapped[str | None] = mapped_column(Text)
    incident_date: Mapped[str | None] = mapped_column(String(32))
    time_from: Mapped[str | None] = mapped_column(String(16))
    time_to: Mapped[str | None] = mapped_column(String(16))
    notes: Mapped[str | None] = mapped_column(Text)


_engine = None
_Session: sessionmaker[Session] | None = None


def _get_engine():
    global _engine, _Session
    if _engine is None:
        _engine = create_engine(DATABASE_URL, pool_pre_ping=True)
        _Session = sessionmaker(bind=_engine, expire_on_commit=False)
        Base.metadata.create_all(_engine)
    return _engine


def create_report_from_confirm(
    *,
    request_row: dict[str, Any],
    video: dict[str, Any],
) -> dict[str, Any] | None:
    """Сохранить подтверждённый результат. None если БД недоступна (не ломаем MVP)."""
    import uuid

    try:
        _get_engine()
        assert _Session is not None
        ex = request_row.get("extracted") or {}
        rid = str(uuid.uuid4())
        row = Report(
            id=rid,
            created_at=datetime.now(timezone.utc),
            request_id=str(request_row.get("id") or ""),
            organization=request_row.get("organization") or ex.get("organization"),
            camera_id=video.get("camera_id"),
            camera_name=video.get("camera_name"),
            media_id=video.get("id"),
            media_url=video.get("media_url"),
            event=video.get("event"),
            label=video.get("label"),
            address=ex.get("address"),
            incident_date=ex.get("date") or video.get("date"),
            time_from=ex.get("time_from") or video.get("time_from"),
            time_to=ex.get("time_to") or video.get("time_to"),
            notes=None,
        )
        with _Session() as s:
            s.add(row)
            s.commit()
            s.refresh(row)
            return {
                "id": row.id,
                "request_id": row.request_id,
                "media_id": row.media_id,
                "created_at": row.created_at.isoformat(),
            }
    except Exception:
        return None


def list_reports(limit: int = 50) -> list[dict[str, Any]]:
    try:
        _get_engine()
        assert _Session is not None
        with _Session() as s:
            rows = s.scalars(select(Report).order_by(Report.created_at.desc()).limit(limit)).all()
            return [
                {
                    "id": r.id,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                    "request_id": r.request_id,
                    "organization": r.organization,
                    "camera_id": r.camera_id,
                    "camera_name": r.camera_name,
                    "media_id": r.media_id,
                    "media_url": r.media_url,
                    "event": r.event,
                    "label": r.label,
                    "address": r.address,
                    "incident_date": r.incident_date,
                    "time_from": r.time_from,
                    "time_to": r.time_to,
                }
                for r in rows
            ]
    except Exception:
        return []
