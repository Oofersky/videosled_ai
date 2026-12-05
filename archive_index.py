"""Configurable FS video archive indexer. Never mutates source files."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SOURCES_PATH = ROOT / "data" / "archive_sources.json"
INDEX_PATH = ROOT / "data" / "archive_index.json"
VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov", ".ts", ".m4v"}

# layout ids:
#   camera_date_file — {root}/{camera_id}/{YYYY-MM-DD}/{HH-MM-SS}.ext
#   camera_datetime  — {root}/{camera_id}/{YYYY-MM-DD_HH-MM-SS}.ext
#   flat_regex       — files under root matching name_regex with named groups

DEFAULT_SOURCES: dict[str, Any] = {
    "sources": [
        {
            "id": "demo_fs",
            "name": "Встроенный архив",
            "root": "fixtures/demo_archive",
            "layout": "camera_date_file",
            "enabled": True,
            "demo": True,
            "name_regex": None,
            "default_segment_minutes": 60,
        }
    ]
}


def _which(bin_name: str) -> str | None:
    return shutil.which(bin_name)


def load_sources() -> dict[str, Any]:
    if not SOURCES_PATH.exists():
        SOURCES_PATH.parent.mkdir(parents=True, exist_ok=True)
        SOURCES_PATH.write_text(json.dumps(DEFAULT_SOURCES, ensure_ascii=False, indent=2), encoding="utf-8")
        return json.loads(json.dumps(DEFAULT_SOURCES))
    return json.loads(SOURCES_PATH.read_text(encoding="utf-8"))


def save_sources(data: dict[str, Any]) -> None:
    SOURCES_PATH.parent.mkdir(parents=True, exist_ok=True)
    SOURCES_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_index() -> dict[str, Any]:
    if not INDEX_PATH.exists():
        return {"updated_at": None, "recordings": [], "gaps": [], "errors": []}
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


def save_index(data: dict[str, Any]) -> None:
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def ffprobe_meta(path: Path) -> dict[str, Any]:
    """Duration/codec/resolution/fps — empty dict if ffprobe missing or file bad."""
    exe = _which("ffprobe")
    if not exe:
        return {}
    cmd = [
        exe, "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    try:
        raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=30)
        data = json.loads(raw.decode("utf-8", errors="replace"))
    except (subprocess.SubprocessError, OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {"corrupt": True}
    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), {}) or {}
    dur = None
    try:
        dur = float(fmt.get("duration") or v.get("duration") or 0) or None
    except (TypeError, ValueError):
        dur = None
    fps = None
    rate = v.get("avg_frame_rate") or v.get("r_frame_rate") or ""
    if isinstance(rate, str) and "/" in rate:
        a, b = rate.split("/", 1)
        try:
            fps = float(a) / float(b) if float(b) else None
        except ValueError:
            fps = None
    return {
        "duration_sec": round(dur, 3) if dur else None,
        "format": (fmt.get("format_name") or path.suffix.lstrip(".")).split(",")[0],
        "codec": v.get("codec_name"),
        "width": v.get("width"),
        "height": v.get("height"),
        "fps": round(fps, 3) if fps else None,
        "size_bytes": int(fmt["size"]) if str(fmt.get("size") or "").isdigit() else path.stat().st_size,
        "corrupt": False,
    }


def _parse_hhmmss(stem: str) -> tuple[int, int, int] | None:
    m = re.match(r"^(\d{1,2})[-_:](\d{2})[-_:](\d{2})$", stem)
    if not m:
        m = re.match(r"^(\d{1,2})[-_:](\d{2})$", stem)
        if not m:
            return None
        return int(m.group(1)), int(m.group(2)), 0
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _rec_id(source_id: str, camera_id: str, path: Path) -> str:
    h = hashlib.sha1(f"{source_id}|{camera_id}|{path.as_posix()}".encode()).hexdigest()[:12]
    return f"idx-{h}"


def _media_url(path: Path) -> str:
    try:
        rel = path.resolve().relative_to(ROOT.resolve())
        return "/" + rel.as_posix()
    except ValueError:
        return path.as_uri()


def _apply_duration(
    start: datetime,
    meta: dict[str, Any],
    default_minutes: int,
    *,
    prefer_layout: bool = False,
) -> tuple[datetime, datetime, float | None, str, float | None]:
    """Return start, end, index_duration_sec, time_confidence, media_duration_sec.

    prefer_layout: demo/ISS-style segments named by start time — search window from
    layout rules; real file length kept separately for FFmpeg (never use OS mtime).
    """
    media_dur = meta.get("duration_sec")
    try:
        media_dur_f = float(media_dur) if media_dur else None
    except (TypeError, ValueError):
        media_dur_f = None
    if prefer_layout or not media_dur_f:
        end = start + timedelta(minutes=max(1, int(default_minutes)))
        conf = "layout_default" if prefer_layout or not media_dur_f else "ffprobe"
        return start, end, float(default_minutes * 60), conf, media_dur_f
    end = start + timedelta(seconds=media_dur_f)
    return start, end, media_dur_f, "ffprobe", media_dur_f


def _scan_camera_date_file(source: dict[str, Any], root: Path) -> tuple[list[dict], list[dict]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    default_min = int(source.get("default_segment_minutes") or 180)
    sid = source["id"]
    for cam_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        camera_id = cam_dir.name
        for day_dir in sorted(p for p in cam_dir.iterdir() if p.is_dir()):
            if not re.match(r"^\d{4}-\d{2}-\d{2}$", day_dir.name):
                continue
            for f in sorted(day_dir.iterdir()):
                if not f.is_file() or f.suffix.lower() not in VIDEO_EXT:
                    continue
                hm = _parse_hhmmss(f.stem)
                if not hm:
                    errors.append({"path": str(f), "error": "time_from_name_unparsed", "needs_clarification": True})
                    continue
                try:
                    start = datetime(
                        int(day_dir.name[:4]), int(day_dir.name[5:7]), int(day_dir.name[8:10]),
                        hm[0], hm[1], hm[2],
                    )
                except ValueError:
                    errors.append({"path": str(f), "error": "invalid_datetime", "needs_clarification": True})
                    continue
                meta = ffprobe_meta(f)
                if meta.get("corrupt"):
                    errors.append({"path": str(f), "error": "corrupt", "needs_clarification": False})
                    rows.append({
                        "id": _rec_id(sid, camera_id, f),
                        "camera_id": camera_id,
                        "path": str(f.resolve()),
                        "media_url": _media_url(f),
                        "date": day_dir.name,
                        "time_from": f"{hm[0]:02d}:{hm[1]:02d}",
                        "time_to": None,
                        "start_iso": start.isoformat(timespec="seconds"),
                        "end_iso": None,
                        "duration_sec": None,
                        "available": False,
                        "source_id": sid,
                        "time_confidence": "unverified",
                        "demo": bool(source.get("demo")),
                        "label": f"{camera_id} · повреждён / недоступен",
                        "media_type": "video",
                        **{k: meta.get(k) for k in ("format", "codec", "width", "height", "fps", "size_bytes")},
                    })
                    continue
                prefer = bool(source.get("demo") or source.get("prefer_layout_duration"))
                start, end, dur, conf, media_dur = _apply_duration(
                    start, meta, default_min, prefer_layout=prefer,
                )
                rows.append({
                    "id": _rec_id(sid, camera_id, f),
                    "camera_id": camera_id,
                    "path": str(f.resolve()),
                    "media_url": _media_url(f),
                    "date": day_dir.name,
                    "time_from": start.strftime("%H:%M"),
                    "time_to": end.strftime("%H:%M"),
                    "start_iso": start.isoformat(timespec="seconds"),
                    "end_iso": end.isoformat(timespec="seconds"),
                    "duration_sec": dur,
                    "media_duration_sec": media_dur,
                    "available": True,
                    "source_id": sid,
                    "time_confidence": conf,
                    "demo": bool(source.get("demo")),
                    "label": f"{camera_id} · {start.strftime('%H:%M')}–{end.strftime('%H:%M')}",
                    "media_type": "video",
                    "format": meta.get("format") or f.suffix.lstrip("."),
                    "codec": meta.get("codec"),
                    "width": meta.get("width"),
                    "height": meta.get("height"),
                    "fps": meta.get("fps"),
                    "size_bytes": meta.get("size_bytes") or f.stat().st_size,
                })
    return rows, errors


def _scan_flat_regex(source: dict[str, Any], root: Path) -> tuple[list[dict], list[dict]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    pattern = source.get("name_regex") or r"^(?P<camera>[A-Za-z0-9_-]+)_(?P<date>\d{4}-\d{2}-\d{2})_(?P<time>\d{2}-\d{2}-\d{2})"
    rx = re.compile(pattern)
    default_min = int(source.get("default_segment_minutes") or 180)
    sid = source["id"]
    for f in sorted(root.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in VIDEO_EXT:
            continue
        m = rx.search(f.stem)
        if not m:
            errors.append({"path": str(f), "error": "name_regex_miss", "needs_clarification": True})
            continue
        gd = m.groupdict()
        camera_id = gd.get("camera") or "UNKNOWN"
        date = gd.get("date")
        traw = (gd.get("time") or "00-00-00").replace(":", "-")
        hm = _parse_hhmmss(traw)
        if not date or not hm:
            errors.append({"path": str(f), "error": "incomplete_groups", "needs_clarification": True})
            continue
        try:
            start = datetime(int(date[:4]), int(date[5:7]), int(date[8:10]), hm[0], hm[1], hm[2])
        except ValueError:
            errors.append({"path": str(f), "error": "invalid_datetime", "needs_clarification": True})
            continue
        meta = ffprobe_meta(f)
        if meta.get("corrupt"):
            errors.append({"path": str(f), "error": "corrupt"})
            continue
        prefer = bool(source.get("demo") or source.get("prefer_layout_duration"))
        start, end, dur, conf, media_dur = _apply_duration(
            start, meta, default_min, prefer_layout=prefer,
        )
        rows.append({
            "id": _rec_id(sid, camera_id, f),
            "camera_id": camera_id,
            "path": str(f.resolve()),
            "media_url": _media_url(f),
            "date": date,
            "time_from": start.strftime("%H:%M"),
            "time_to": end.strftime("%H:%M"),
            "start_iso": start.isoformat(timespec="seconds"),
            "end_iso": end.isoformat(timespec="seconds"),
            "duration_sec": dur,
            "media_duration_sec": media_dur,
            "available": True,
            "source_id": sid,
            "time_confidence": conf,
            "demo": bool(source.get("demo")),
            "label": f"{camera_id} · {start.strftime('%H:%M')}–{end.strftime('%H:%M')}",
            "media_type": "video",
            "format": meta.get("format") or f.suffix.lstrip("."),
            "codec": meta.get("codec"),
            "width": meta.get("width"),
            "height": meta.get("height"),
            "fps": meta.get("fps"),
            "size_bytes": meta.get("size_bytes") or f.stat().st_size,
        })
    return rows, errors


def scan_source(source: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    root = Path(source["root"])
    if not root.is_absolute():
        root = ROOT / root
    if not root.exists():
        return [], [{"path": str(root), "error": "root_missing"}]
    layout = source.get("layout") or "camera_date_file"
    if layout == "flat_regex":
        return _scan_flat_regex(source, root)
    return _scan_camera_date_file(source, root)


def detect_gaps(recordings: list[dict[str, Any]], gap_minutes: float = 5.0) -> list[dict[str, Any]]:
    """Gaps between consecutive available segments per camera/day (layout-based)."""
    by: dict[tuple[str, str], list[dict]] = {}
    for r in recordings:
        if not r.get("available") or not r.get("start_iso") or not r.get("end_iso"):
            continue
        key = (r["camera_id"], r["date"])
        by.setdefault(key, []).append(r)
    gaps: list[dict[str, Any]] = []
    for (cam, day), items in by.items():
        items.sort(key=lambda x: x["start_iso"])
        for a, b in zip(items, items[1:]):
            end_a = datetime.fromisoformat(a["end_iso"])
            start_b = datetime.fromisoformat(b["start_iso"])
            miss = (start_b - end_a).total_seconds() / 60.0
            if miss > gap_minutes:
                gaps.append({
                    "camera_id": cam,
                    "date": day,
                    "gap_from": a["end_iso"],
                    "gap_to": b["start_iso"],
                    "minutes": round(miss, 1),
                })
    return gaps


def reindex(*, source_ids: list[str] | None = None) -> dict[str, Any]:
    cfg = load_sources()
    sources = [s for s in cfg.get("sources") or [] if s.get("enabled", True)]
    if source_ids:
        want = set(source_ids)
        sources = [s for s in sources if s.get("id") in want]
    all_rows: list[dict[str, Any]] = []
    all_errors: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for src in sources:
        rows, errs = scan_source(src)
        all_rows.extend(rows)
        all_errors.extend(errs)
    gaps = detect_gaps(all_rows)
    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "index_ms": round((time.perf_counter() - t0) * 1000),
        "recordings": all_rows,
        "gaps": gaps,
        "errors": all_errors,
        "count": len(all_rows),
        "available_count": sum(1 for r in all_rows if r.get("available")),
    }
    save_index(payload)
    return payload


def add_source(
    *,
    source_id: str,
    name: str,
    root: str,
    layout: str = "camera_date_file",
    name_regex: str | None = None,
    default_segment_minutes: int = 180,
    demo: bool = False,
) -> dict[str, Any]:
    cfg = load_sources()
    sources = [s for s in (cfg.get("sources") or []) if s.get("id") != source_id]
    # connecting a real archive switches service to «connected» mode
    if not demo:
        cfg["mode"] = "connected"
    mode = archive_mode(cfg)
    sources.append({
        "id": source_id,
        "name": name,
        "root": root,
        "layout": layout,
        "enabled": (bool(demo) and mode == "demo") or ((not demo) and mode == "connected"),
        "demo": demo,
        "name_regex": name_regex,
        "default_segment_minutes": default_segment_minutes,
    })
    for s in sources:
        is_demo = bool(s.get("demo"))
        s["enabled"] = is_demo if mode == "demo" else (not is_demo)
    cfg["sources"] = sources
    save_sources(cfg)
    return cfg


def archive_mode(cfg: dict[str, Any] | None = None) -> str:
    data = cfg if cfg is not None else load_sources()
    mode = str(data.get("mode") or "demo").strip().lower()
    return mode if mode in ("demo", "connected") else "demo"


def set_archive_mode(mode: str) -> dict[str, Any]:
    """demo = only demo sources; connected = only non-demo (expert HDD / production)."""
    mode = str(mode or "demo").strip().lower()
    if mode not in ("demo", "connected"):
        raise ValueError("mode: demo|connected")
    cfg = load_sources()
    cfg["mode"] = mode
    sources = list(cfg.get("sources") or [])
    for s in sources:
        is_demo = bool(s.get("demo"))
        s["enabled"] = is_demo if mode == "demo" else (not is_demo)
    cfg["sources"] = sources
    save_sources(cfg)
    return cfg


def index_stats() -> dict[str, Any]:
    idx = load_index()
    src = load_sources()
    return {
        "mode": archive_mode(src),
        "updated_at": idx.get("updated_at"),
        "count": idx.get("count") or len(idx.get("recordings") or []),
        "available_count": idx.get("available_count"),
        "gaps": len(idx.get("gaps") or []),
        "errors": len(idx.get("errors") or []),
        "sources": [
            {"id": s.get("id"), "name": s.get("name"), "root": s.get("root"),
             "layout": s.get("layout"), "enabled": s.get("enabled", True), "demo": s.get("demo")}
            for s in (src.get("sources") or [])
        ],
    }
