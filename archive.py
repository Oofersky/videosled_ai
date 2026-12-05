"""Video archive query: FS index first, legacy data/archive.json as fallback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from archive_index import load_index

ROOT = Path(__file__).resolve().parent
ARCHIVE_PATH = ROOT / "data" / "archive.json"


def _legacy_iso(date_iso: str | None, hm: str | None, *, end: bool = False) -> str | None:
    day = (date_iso or "")[:10]
    if len(day) < 10:
        return None
    t = (hm or ("23:59" if end else "00:00")).strip()
    if len(t) >= 5 and t[2] == ":":
        hh, mm = int(t[:2]), int(t[3:5])
    else:
        hh, mm = (23, 59) if end else (0, 0)
    return f"{day}T{hh:02d}:{mm:02d}:00"


def load_legacy_archive() -> list[dict[str, Any]]:
    if not ARCHIVE_PATH.exists():
        return []
    data = json.loads(ARCHIVE_PATH.read_text(encoding="utf-8"))
    rows = []
    for row in data.get("recordings") or []:
        r = dict(row)
        r.setdefault("available", True)
        r.setdefault("source_id", "legacy_json")
        r.setdefault("time_confidence", "legacy")
        # extract_for_request ждёт start_iso/end_iso — собираем из date + time_*
        if not r.get("start_iso"):
            iso = _legacy_iso(r.get("date"), r.get("time_from"))
            if iso:
                r["start_iso"] = iso
        if not r.get("end_iso"):
            iso = _legacy_iso(r.get("date"), r.get("time_to"), end=True)
            if iso:
                r["end_iso"] = iso
        rows.append(r)
    return rows


def load_archive() -> list[dict[str, Any]]:
    """FS-индекс + legacy JSON (ситуационные фото/видео ДТП/пожар/драка не теряем)."""
    idx = load_index()
    indexed = list(idx.get("recordings") or [])
    legacy = load_legacy_archive()
    if not indexed:
        return legacy
    if not legacy:
        return indexed
    seen = {
        (r.get("camera_id"), r.get("date"), r.get("media_url") or r.get("path"))
        for r in indexed
    }
    out = list(indexed)
    for row in legacy:
        key = (row.get("camera_id"), row.get("date"), row.get("media_url") or row.get("path"))
        if key in seen:
            continue
        out.append(row)
        seen.add(key)
    return out


def _hm(s: str | None) -> int | None:
    if not s:
        return None
    m = s.strip()
    if len(m) >= 5 and m[2] == ":":
        return int(m[:2]) * 60 + int(m[3:5])
    return None


def _overlaps(a0: int | None, a1: int | None, b0: int, b1: int) -> bool:
    if a0 is None and a1 is None:
        return True
    start = a0 if a0 is not None else 0
    end = a1 if a1 is not None else 24 * 60
    return start < b1 and end > b0


def find_recordings(
    *,
    camera_id: str | None,
    date_iso: str | None,
    time_from: str | None = None,
    time_to: str | None = None,
    pad_minutes: int = 0,
    include_unavailable: bool = False,
) -> list[dict[str, Any]]:
    day = (date_iso or "")[:10]
    t0, t1 = _hm(time_from), _hm(time_to)
    if pad_minutes and t0 is not None:
        t0 = max(0, t0 - int(pad_minutes))
    if pad_minutes and t1 is not None:
        t1 = min(24 * 60, t1 + int(pad_minutes))
    hits: list[dict[str, Any]] = []
    for row in load_archive():
        if camera_id and row.get("camera_id") != camera_id:
            continue
        if day and row.get("date") != day:
            continue
        if not include_unavailable and row.get("available") is False:
            continue
        rs, re_ = _hm(row.get("time_from")), _hm(row.get("time_to"))
        if rs is None or re_ is None:
            continue
        if not _overlaps(t0, t1, rs, re_):
            continue
        clip = dict(row)
        clip["clip_from"] = time_from or row.get("time_from")
        clip["clip_to"] = time_to or row.get("time_to")
        clip["pad_minutes"] = int(pad_minutes or 0)
        hits.append(clip)

    def _rank(r: dict) -> tuple:
        ev = r.get("event") or ""
        pri = 0 if ev == "dtp" else (1 if ev in ("road_crack", "road_damage") else 2)
        return (pri, r.get("date") or "", r.get("time_from") or "")

    hits.sort(key=_rank)
    return hits


def camera_index_dates(camera_id: str) -> list[str]:
    days = sorted({
        str(r.get("date"))
        for r in load_archive()
        if r.get("camera_id") == camera_id and r.get("date") and r.get("available", True)
    })
    return days


def index_has_camera(camera_id: str) -> bool:
    return any(r.get("camera_id") == camera_id for r in load_archive())


def coverage_report(
    *,
    camera_id: str,
    date_iso: str,
    time_from: str | None,
    time_to: str | None,
    pad_minutes: int = 0,
    catalog_dates: list[str] | None = None,
    catalog_always: bool = False,
) -> dict[str, Any]:
    """Diagnose archive situation for one camera (§14 — distinct codes, not «видео не найдено»)."""
    if not (date_iso or "").strip():
        return {"code": "incomplete_request", "recordings": [], "partial": False, "detail": None}
    day = date_iso[:10]
    hits = find_recordings(
        camera_id=camera_id,
        date_iso=day,
        time_from=time_from,
        time_to=time_to,
        pad_minutes=pad_minutes,
    )
    if hits:
        return {"code": "ok", "recordings": hits, "partial": False, "detail": None}

    day_hits = find_recordings(camera_id=camera_id, date_iso=day, time_from=None, time_to=None)
    if day_hits:
        slots = ", ".join(
            f"{r.get('time_from')}–{r.get('time_to')}" for r in day_hits[:6]
        )
        detail = f"За {day} в индексе есть слоты: {slots}."
        if time_from or time_to:
            detail += f" Запрошено: {time_from or '…'}–{time_to or '…'}."
        return {
            "code": "archive_partial",
            "recordings": [],
            "day_recordings": day_hits,
            "partial": True,
            "detail": detail,
        }

    indexed_days = camera_index_dates(camera_id)
    if not index_has_camera(camera_id):
        cat_claim = bool(catalog_always or (catalog_dates and day in catalog_dates))
        detail = (
            f"В карточке камеры дата {day} отмечена, но файлов в индексе нет."
            if cat_claim
            else f"В подключённом индексе нет ни одного файла камеры {camera_id}."
        )
        return {
            "code": "archive_not_in_index",
            "recordings": [],
            "partial": False,
            "detail": detail,
            "indexed_dates": indexed_days,
        }

    # camera has other days in index, but not this day
    sample = ", ".join(indexed_days[-5:]) if indexed_days else "—"
    detail = f"В индексе есть другие даты этой камеры: {sample}. Даты {day} нет."
    return {
        "code": "archive_retention",
        "recordings": [],
        "partial": False,
        "detail": detail,
        "indexed_dates": indexed_days,
    }
