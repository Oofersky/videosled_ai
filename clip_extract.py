"""Extract request-window fragments with FFmpeg. Never modifies archive sources."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
CLIPS_DIR = ROOT / "data" / "uploads" / "clips"


def _which(name: str) -> str | None:
    found = shutil.which(name)
    if found or name.lower() != "ffmpeg":
        return found
    # imageio-ffmpeg ships a local binary for machines without a system install.
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        return exe if Path(exe).is_file() else None
    except (ImportError, RuntimeError):
        pass
    # imageio-ffmpeg wheels may not be installed in the active environment.
    # Docker images often provide the executable directly in PATH; also check
    # common bundled locations before reporting extraction unavailable.
    candidates = (
        ROOT / "ffmpeg.exe",
        ROOT / "bin" / "ffmpeg.exe",
        ROOT / "ffmpeg",
        ROOT / "bin" / "ffmpeg",
    )
    return next((str(path) for path in candidates if path.is_file()), None)


def _hm_to_min(s: str | None) -> int | None:
    if not s:
        return None
    m = s.strip()
    if len(m) >= 5 and m[2] == ":":
        return int(m[:2]) * 60 + int(m[3:5])
    return None


def expand_window(
    date_iso: str,
    time_from: str | None,
    time_to: str | None,
    pad_minutes: int = 0,
) -> dict[str, Any]:
    """Official interval + optional pad (pad is extra search, not a substitute for official times)."""
    day = date_iso[:10]
    y, mo, d = int(day[:4]), int(day[5:7]), int(day[8:10])
    t0 = _hm_to_min(time_from)
    t1 = _hm_to_min(time_to)
    if t0 is None:
        t0 = 0
    if t1 is None:
        t1 = 24 * 60
    if t1 <= t0:
        t1 = t0 + 1
    official_start = datetime(y, mo, d, t0 // 60, t0 % 60)
    official_end = datetime(y, mo, d, min(t1 // 60, 23), t1 % 60 if t1 < 24 * 60 else 59)
    if t1 >= 24 * 60:
        official_end = datetime(y, mo, d, 23, 59)
    pad = max(0, int(pad_minutes or 0))
    search_start = official_start - timedelta(minutes=pad)
    search_end = official_end + timedelta(minutes=pad)
    return {
        "official_from": official_start.strftime("%H:%M"),
        "official_to": official_end.strftime("%H:%M"),
        "search_from": search_start.strftime("%H:%M"),
        "search_to": search_end.strftime("%H:%M"),
        "pad_minutes": pad,
        "official_start": official_start,
        "official_end": official_end,
        "search_start": search_start,
        "search_end": search_end,
        "date": day,
    }


def _overlap_offsets(
    rec_start: datetime,
    rec_end: datetime,
    win_start: datetime,
    win_end: datetime,
    media_duration_sec: float | None,
) -> tuple[float, float] | None:
    """Seconds inside the media file for the overlapping window."""
    ov0 = max(rec_start, win_start)
    ov1 = min(rec_end, win_end)
    if ov1 <= ov0:
        return None
    index_len = max((rec_end - rec_start).total_seconds(), 1.0)
    media_len = float(media_duration_sec) if media_duration_sec and media_duration_sec > 0 else index_len
    # Map archive timeline → media timeline (demo short files: clamp to media length)
    scale = media_len / index_len if index_len > media_len else 1.0
    off0 = (ov0 - rec_start).total_seconds() * scale
    off1 = (ov1 - rec_start).total_seconds() * scale
    off0 = max(0.0, min(off0, max(media_len - 0.1, 0.0)))
    off1 = max(off0 + 0.1, min(off1, media_len))
    return off0, off1


def _run_ffmpeg(src: Path, dst: Path, ss: float, dur: float) -> bool:
    exe = _which("ffmpeg")
    if not exe:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        exe, "-y", "-ss", f"{ss:.3f}", "-i", str(src),
        "-t", f"{dur:.3f}", "-c", "copy", "-avoid_negative_ts", "make_zero",
        str(dst),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        return dst.exists() and dst.stat().st_size > 0
    except (subprocess.SubprocessError, OSError):
        # re-encode fallback
        cmd2 = [
            exe, "-y", "-ss", f"{ss:.3f}", "-i", str(src),
            "-t", f"{dur:.3f}", "-c:v", "libx264", "-c:a", "aac", "-movflags", "+faststart",
            str(dst),
        ]
        try:
            subprocess.run(cmd2, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
            return dst.exists() and dst.stat().st_size > 0
        except (subprocess.SubprocessError, OSError):
            return False


def extract_from_recording(
    rec: dict[str, Any],
    *,
    win_start: datetime,
    win_end: datetime,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Cut one overlapping fragment; falls back to source media_url if ffmpeg fails."""
    out = dict(rec)
    out["source_media_url"] = rec.get("media_url")
    path = Path(rec.get("path") or "")
    if not path.is_file():
        # relative media_url under ROOT
        url = (rec.get("media_url") or "").lstrip("/")
        cand = ROOT / url
        if cand.is_file():
            path = cand
    if not rec.get("start_iso") or not rec.get("end_iso"):
        out["extract_status"] = "no_timeline"
        return out
    rec_start = datetime.fromisoformat(rec["start_iso"])
    rec_end = datetime.fromisoformat(rec["end_iso"])
    media_dur = rec.get("media_duration_sec") or rec.get("duration_sec")
    offs = _overlap_offsets(rec_start, rec_end, win_start, win_end, media_dur)
    if not offs:
        out["extract_status"] = "no_overlap"
        return out
    ss, ee = offs
    dur = max(ee - ss, 0.1)
    ov0 = max(rec_start, win_start)
    ov1 = min(rec_end, win_end)
    out["clip_from"] = ov0.strftime("%H:%M:%S")
    out["clip_to"] = ov1.strftime("%H:%M:%S")
    out["clip_offset_sec"] = round(ss, 3)
    out["clip_duration_sec"] = round(dur, 3)

    if not path.is_file():
        out["extract_status"] = "source_missing"
        return out

    key = hashlib.sha1(
        f"{rec.get('id')}|{ss:.2f}|{dur:.2f}|{request_id or ''}".encode()
    ).hexdigest()[:16]
    dst = CLIPS_DIR / f"{key}.mp4"
    def _clip_url(p: Path) -> str:
        # app.mount("/uploads", data/uploads)
        return "/uploads/clips/" + p.name

    if dst.exists() and dst.stat().st_size > 0:
        out["media_url"] = _clip_url(dst)
        out["extract_status"] = "cached"
        out["extracted_path"] = str(dst)
        return out

    if _run_ffmpeg(path, dst, ss, dur):
        out["media_url"] = _clip_url(dst)
        out["extract_status"] = "ok"
        out["extracted_path"] = str(dst)
        out["sha256"] = hashlib.sha256(dst.read_bytes()).hexdigest()
        return out

    # shortcut: short demo — serve whole source file with clip labels
    out["extract_status"] = "passthrough"
    out["media_url"] = rec.get("media_url") or ("/" + path.relative_to(ROOT).as_posix())
    out["extract_note"] = "FFmpeg недоступен или ошибка — показан исходный файл сегмента"
    return out


def extract_event_context(
    video: dict[str, Any],
    *,
    at_seconds: float,
    context_before: float = 2.0,
    context_after: float = 4.0,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Cut a small source-timeline excerpt around a detected event."""
    out = dict(video)
    source_url = video.get("source_media_url") or video.get("media_url") or ""
    local_url = str(source_url).lstrip("/")
    if local_url.startswith("uploads/"):
        local_url = "data/" + local_url
    source = ROOT / local_url
    if not source.is_file() and video.get("path"):
        candidate = Path(str(video["path"]))
        if candidate.is_file():
            source = candidate
    if not source.is_file():
        out["event_clip_status"] = "source_missing"
        return out
    try:
        event_at = max(0.0, float(at_seconds))
        source_duration = float(video.get("media_duration_sec") or 0)
    except (TypeError, ValueError):
        out["event_clip_status"] = "invalid_timeline"
        return out
    start = max(0.0, event_at - max(0.0, context_before))
    end = event_at + max(0.1, context_after)
    if source_duration > 0:
        end = min(end, source_duration)
    duration = end - start
    if duration <= 0.1:
        out["event_clip_status"] = "empty_context"
        return out
    key = hashlib.sha1(
        f"event|{video.get('id')}|{event_at:.2f}|{request_id or ''}".encode()
    ).hexdigest()[:16]
    dst = CLIPS_DIR / f"event-{key}.mp4"
    if not (dst.exists() and dst.stat().st_size > 0) and not _run_ffmpeg(source, dst, start, duration):
        out["event_clip_status"] = "ffmpeg_error"
        return out
    out["source_media_url"] = "/" + source.relative_to(ROOT).as_posix()
    out["media_url"] = "/uploads/clips/" + dst.name
    out["event_clip_status"] = "ok"
    out["event_at_seconds"] = round(event_at, 3)
    out["clip_offset_sec"] = round(start, 3)
    out["clip_duration_sec"] = round(duration, 3)
    out["context_before_sec"] = round(event_at - start, 3)
    out["context_after_sec"] = round(max(0.0, end - event_at), 3)
    out["extract_status"] = "event_context"
    return out


def extract_for_request(
    recordings: list[dict[str, Any]],
    *,
    date_iso: str,
    time_from: str | None,
    time_to: str | None,
    pad_minutes: int = 0,
    request_id: str | None = None,
) -> dict[str, Any]:
    win = expand_window(date_iso, time_from, time_to, pad_minutes)
    clips: list[dict[str, Any]] = []
    for rec in recordings:
        if not rec.get("available", True):
            continue
        clip = extract_from_recording(
            rec,
            win_start=win["search_start"],
            win_end=win["search_end"],
            request_id=request_id,
        )
        if clip.get("extract_status") in ("ok", "cached", "passthrough"):
            clip["official_from"] = win["official_from"]
            clip["official_to"] = win["official_to"]
            clip["search_from"] = win["search_from"]
            clip["search_to"] = win["search_to"]
            clip["pad_minutes"] = win["pad_minutes"]
            clips.append(clip)
    return {"window": {k: v for k, v in win.items() if not isinstance(v, datetime)}, "clips": clips}
