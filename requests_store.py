"""Official request cards + status machine — SQLite persistence."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
# lives under uploads so docker volume case2_uploads persists it
DB_PATH = ROOT / "data" / "uploads" / "videoassistant.db"
JSON_LEGACY = ROOT / "data" / "requests.json"
_lock = threading.Lock()

STATUSES = (
    "uploaded",
    "analyzing",
    "needs_clarification",
    "cameras_found",
    "ready_for_review",
    "completed",
)

STATUS_RU = {
    "uploaded": "Загружен",
    "analyzing": "Анализируется",
    "needs_clarification": "Требует уточнения",
    "cameras_found": "Камеры найдены",
    "ready_for_review": "Готов к проверке",
    "completed": "Завершён",
}

EVENT_RU = {
    "created": "Создано",
    "status": "Статус",
    "updated": "Обновление",
    "camera": "Камера",
    "video": "Видео",
}

FIELD_RU = {
    "extracted": "поля запроса",
    "warnings": "предупреждения",
    "missing": "незаполненные поля",
    "ambiguous_address": "неоднозначный адрес",
    "camera_match": "подбор камер",
    "selected_camera_id": "выбранная камера",
    "videos": "видеозаписи",
    "search_history": "история поиска",
    "selected_video_ids": "выбранные эпизоды",
    "confirmed_video_id": "подтверждённая запись",
    "ai_used": "анализ ИИ",
    "ocr_used": "OCR",
    "organization": "организация",
    "pdf_name": "файл",
    "pdf_path": "файл",
    "status": "статус",
    "notes": "заметки",
}

# служебные правки — не засоряют историю
_SILENT_PATCH_KEYS = frozenset({"pdf_path", "updated_at"})

_JSON_FIELDS = (
    "extracted",
    "warnings",
    "missing",
    "camera_match",
    "videos",
    "search_history",
    "selected_video_ids",
    "export_package",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


def _init_db() -> None:
    with _conn() as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS requests (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                status TEXT NOT NULL,
                organization TEXT,
                pdf_name TEXT,
                pdf_path TEXT,
                extracted TEXT,
                warnings TEXT,
                missing TEXT,
                ambiguous_address INTEGER DEFAULT 0,
                camera_match TEXT,
            selected_camera_id TEXT,
            videos TEXT,
            search_history TEXT,
            selected_video_ids TEXT,
                confirmed_video_id TEXT,
                ai_used INTEGER DEFAULT 0,
                ocr_used INTEGER DEFAULT 0,
                notes TEXT
            );
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT,
                at TEXT NOT NULL,
                event TEXT NOT NULL,
                detail TEXT,
                status TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_history_at ON history(at DESC);
            CREATE INDEX IF NOT EXISTS idx_req_status ON requests(status);
            """
        )
        columns = {row[1] for row in c.execute("PRAGMA table_info(requests)").fetchall()}
        for name in ("search_history", "selected_video_ids", "export_package"):
            if name not in columns:
                c.execute(f"ALTER TABLE requests ADD COLUMN {name} TEXT")
    _migrate_json_once()


def _migrate_json_once() -> None:
    if not JSON_LEGACY.exists():
        return
    with _conn() as c:
        n = c.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
        if n:
            return
        try:
            data = json.loads(JSON_LEGACY.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        for row in data.get("requests") or []:
            _upsert(c, row, log=False)
        c.commit()
    JSON_LEGACY.rename(JSON_LEGACY.with_suffix(".json.bak"))


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for k in _JSON_FIELDS:
        raw = d.get(k)
        if isinstance(raw, str):
            try:
                d[k] = json.loads(raw) if raw else ({} if k in ("extracted", "camera_match", "export_package") else [])
            except json.JSONDecodeError:
                d[k] = {} if k in ("extracted", "camera_match", "export_package") else []
    d["ambiguous_address"] = bool(d.get("ambiguous_address"))
    d["ai_used"] = bool(d.get("ai_used"))
    d["ocr_used"] = bool(d.get("ocr_used"))
    return d


def _upsert(c: sqlite3.Connection, row: dict[str, Any], *, log: bool = True) -> None:
    payload = {
        "id": row["id"],
        "created_at": row.get("created_at") or _now(),
        "updated_at": row.get("updated_at") or _now(),
        "status": row.get("status") or "uploaded",
        "organization": row.get("organization"),
        "pdf_name": row.get("pdf_name"),
        "pdf_path": row.get("pdf_path"),
        "extracted": json.dumps(row.get("extracted") or {}, ensure_ascii=False),
        "warnings": json.dumps(row.get("warnings") or [], ensure_ascii=False),
        "missing": json.dumps(row.get("missing") or [], ensure_ascii=False),
        "ambiguous_address": 1 if row.get("ambiguous_address") else 0,
        "camera_match": json.dumps(row.get("camera_match"), ensure_ascii=False)
        if row.get("camera_match") is not None
        else None,
        "selected_camera_id": row.get("selected_camera_id"),
        "videos": json.dumps(row.get("videos") or [], ensure_ascii=False),
        "search_history": json.dumps(row.get("search_history") or [], ensure_ascii=False),
        "selected_video_ids": json.dumps(row.get("selected_video_ids") or [], ensure_ascii=False),
        "export_package": json.dumps(row.get("export_package") or {}, ensure_ascii=False),
        "confirmed_video_id": row.get("confirmed_video_id"),
        "ai_used": 1 if row.get("ai_used") else 0,
        "ocr_used": 1 if row.get("ocr_used") else 0,
        "notes": row.get("notes") or "",
    }
    c.execute(
        """
        INSERT INTO requests (
            id, created_at, updated_at, status, organization, pdf_name, pdf_path,
            extracted, warnings, missing, ambiguous_address, camera_match,
            selected_camera_id, videos, search_history, selected_video_ids, export_package,
            confirmed_video_id, ai_used, ocr_used, notes
        ) VALUES (
            :id, :created_at, :updated_at, :status, :organization, :pdf_name, :pdf_path,
            :extracted, :warnings, :missing, :ambiguous_address, :camera_match,
            :selected_camera_id, :videos, :search_history, :selected_video_ids, :export_package,
            :confirmed_video_id, :ai_used, :ocr_used, :notes
        )
        ON CONFLICT(id) DO UPDATE SET
            updated_at=excluded.updated_at,
            status=excluded.status,
            organization=excluded.organization,
            pdf_name=excluded.pdf_name,
            pdf_path=excluded.pdf_path,
            extracted=excluded.extracted,
            warnings=excluded.warnings,
            missing=excluded.missing,
            ambiguous_address=excluded.ambiguous_address,
            camera_match=excluded.camera_match,
            selected_camera_id=excluded.selected_camera_id,
            videos=excluded.videos,
            search_history=excluded.search_history,
            selected_video_ids=excluded.selected_video_ids,
            export_package=excluded.export_package,
            confirmed_video_id=excluded.confirmed_video_id,
            ai_used=excluded.ai_used,
            ocr_used=excluded.ocr_used,
            notes=excluded.notes
        """,
        payload,
    )


def _detail_fields(keys: list[str] | set[str]) -> str:
    labels = [FIELD_RU.get(k, k) for k in sorted(keys) if k not in _SILENT_PATCH_KEYS]
    # уникальные подписи (pdf_name/pdf_path → «файл»)
    out: list[str] = []
    for lab in labels:
        if lab not in out:
            out.append(lab)
    return ", ".join(out)


def _log(c: sqlite3.Connection, request_id: str | None, event: str, detail: str = "", status: str | None = None) -> None:
    event_ru = EVENT_RU.get(event, event)
    # не пишем подряд одинаковую строку (двойной клик / повторный select)
    prev = c.execute(
        "SELECT event, detail, status FROM history WHERE request_id=? ORDER BY id DESC LIMIT 1",
        (request_id,),
    ).fetchone()
    if prev and prev["event"] == event_ru and (prev["detail"] or "") == (detail or "") and prev["status"] == status:
        return
    c.execute(
        "INSERT INTO history (request_id, at, event, detail, status) VALUES (?, ?, ?, ?, ?)",
        (request_id, _now(), event_ru, detail, status),
    )


_init_db()


def list_requests(*, status: str | None = None, q: str | None = None) -> list[dict[str, Any]]:
    with _lock, _conn() as c:
        rows = [_row_to_dict(r) for r in c.execute("SELECT * FROM requests").fetchall()]
    if status:
        rows = [r for r in rows if r.get("status") == status]
    if q:
        needle = q.lower().strip()
        rows = [r for r in rows if needle in json.dumps(r, ensure_ascii=False).lower()]
    rows.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    return rows


def get_request(req_id: str) -> dict[str, Any] | None:
    with _lock, _conn() as c:
        row = c.execute("SELECT * FROM requests WHERE id=?", (req_id,)).fetchone()
        return _row_to_dict(row) if row else None


def create_request(
    *,
    org: str | None = None,
    pdf_name: str | None = None,
    pdf_path: str | None = None,
) -> dict[str, Any]:
    row = {
        "id": str(uuid.uuid4()),
        "created_at": _now(),
        "updated_at": _now(),
        "status": "uploaded",
        "organization": org or "Не указана",
        "pdf_name": pdf_name,
        "pdf_path": pdf_path,
        "extracted": {
            "address": None,
            "date": None,
            "time_from": None,
            "time_to": None,
            "place_description": None,
            "organization": org,
            "raw_excerpt": None,
        },
        "warnings": [],
        "missing": [],
        "ambiguous_address": False,
        "camera_match": None,
        "selected_camera_id": None,
        "videos": [],
        "search_history": [],
        "selected_video_ids": [],
        "confirmed_video_id": None,
        "ai_used": False,
        "ocr_used": False,
        "notes": "",
    }
    with _lock, _conn() as c:
        _upsert(c, row)
        base = Path(pdf_name or "").name or "—"
        _log(c, row["id"], "created", f"Файл: {base}", "uploaded")
        c.commit()
    return dict(row)


def update_request(req_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
    with _lock, _conn() as c:
        row = c.execute("SELECT * FROM requests WHERE id=?", (req_id,)).fetchone()
        if not row:
            return None
        merged = _row_to_dict(row)
        old_status = merged.get("status")
        for k, v in patch.items():
            if k == "extracted" and isinstance(v, dict):
                merged["extracted"] = {**(merged.get("extracted") or {}), **v}
            else:
                merged[k] = v
        merged["updated_at"] = _now()
        _upsert(c, merged)
        keys = set(patch.keys())
        if "status" in patch and patch["status"] != old_status:
            _log(
                c,
                req_id,
                "status",
                f"{STATUS_RU.get(old_status, old_status)} → {STATUS_RU.get(patch['status'], patch['status'])}",
                patch["status"],
            )
        elif keys - _SILENT_PATCH_KEYS:
            detail = _detail_fields(keys)
            if detail:
                _log(c, req_id, "updated", detail, merged.get("status"))
        c.commit()
        return dict(merged)


def set_status(req_id: str, status: str) -> dict[str, Any] | None:
    if status not in STATUSES:
        raise ValueError(f"unknown status: {status}")
    return update_request(req_id, {"status": status})


def _localize_history_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Старые записи с english event/detail → русский для UI. None = скрыть."""
    out = dict(row)
    ev = out.get("event") or ""
    out["event"] = EVENT_RU.get(ev, ev)
    detail = out.get("detail") or ""
    if detail.startswith("PDF:"):
        out["detail"] = "Файл:" + detail[4:]
        detail = out["detail"]
    if detail and "→" not in detail:
        parts = [p.strip() for p in detail.split(",") if p.strip()]
        if parts and all(p.replace("_", "").isalnum() for p in parts):
            if set(parts) <= _SILENT_PATCH_KEYS:
                return None
            localized = _detail_fields(parts)
            if localized:
                out["detail"] = localized
    return out


def history(*, limit: int = 80, request_id: str | None = None) -> list[dict[str, Any]]:
    with _lock, _conn() as c:
        # берём с запасом — потом схлопнем дубли
        fetch_n = min(limit * 3, 400)
        if request_id:
            rows = c.execute(
                "SELECT * FROM history WHERE request_id=? ORDER BY id DESC LIMIT ?",
                (request_id, fetch_n),
            ).fetchall()
        else:
            rows = c.execute(
                "SELECT * FROM history ORDER BY id DESC LIMIT ?",
                (fetch_n,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = _localize_history_row(dict(r))
            if item is None:
                continue
            if out and all(
                out[-1].get(k) == item.get(k) for k in ("request_id", "event", "detail", "status")
            ):
                continue
            out.append(item)
            if len(out) >= limit:
                break
        return out


def stats() -> dict[str, Any]:
    rows = list_requests()
    by = {s: 0 for s in STATUSES}
    for r in rows:
        st = r.get("status")
        if st in by:
            by[st] += 1
    return {
        "total": len(rows),
        "by_status": by,
        "completed": by["completed"],
        "needs_clarification": by["needs_clarification"],
        "in_queue": sum(by[s] for s in STATUSES if s not in ("completed",)),
        "status_ru": STATUS_RU,
        "demo_disclaimer": True,
    }
