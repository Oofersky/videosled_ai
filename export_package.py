"""Local export package for confirmed materials — never auto-sends externally."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
EXPORT_DIR = ROOT / "data" / "uploads" / "exports"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot(src: Path, dst: Path, offset_sec: float = 0) -> bool:
    exe = shutil.which("ffmpeg")
    if not exe:
        return False
    try:
        subprocess.run(
            [exe, "-y", "-ss", str(max(0, offset_sec)), "-i", str(src), "-frames:v", "1", str(dst)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60,
        )
    except (subprocess.SubprocessError, OSError):
        return False
    return dst.is_file() and dst.stat().st_size > 0


def build_export_package(
    request_row: dict[str, Any], video: dict[str, Any], *, selected_videos: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    rid = request_row.get("id") or "req"
    safe_rid = re.sub(r"[^A-Za-z0-9_-]", "_", str(rid))[:80] or "req"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    work = EXPORT_DIR / f"{safe_rid}_{stamp}"
    work.mkdir(parents=True, exist_ok=True)

    ex = request_row.get("extracted") or {}
    media_url = str(video.get("media_url") or "").lstrip("/")
    allowed = ((ROOT / "fixtures").resolve(), (ROOT / "data" / "uploads").resolve())
    src_value = video.get("extracted_path") or video.get("path") or media_url
    src_candidate = Path(str(src_value))
    src = (src_candidate if src_candidate.is_absolute() else ROOT / src_candidate).resolve()
    if not src.exists() and media_url:
        served_url = (ROOT / ("data/" + media_url if media_url.startswith("uploads/") else media_url)).resolve()
        if served_url.exists():
            src = served_url
    if not media_url or not src.is_file() or not any(src == root or root in src.parents for root in allowed):
        raise FileNotFoundError("Исходный видеофайл недоступен в разрешённой локальной папке")
    (work / "media").mkdir(exist_ok=True)
    episode_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(video.get("id") or rid))[:80] or "episode"
    copied = work / "media" / f"{episode_id}_{src.name}"
    shutil.copy2(src, copied)
    checksum = _sha256(copied)
    if (video.get("media_type") or "video") == "video":
        snapshot = work / "media" / f"{episode_id}_snapshot.jpg"
        offset = float(video.get("best_t") or video.get("clip_offset_sec") or 0)
        if _snapshot(src, snapshot, offset):
            video["snapshot_file"] = snapshot.name
            video["snapshot_sha256"] = _sha256(snapshot)
        else:
            video["snapshot_error"] = "Не удалось извлечь кадр из исходного видео (FFmpeg отсутствует или ошибка декодирования)."
    manifest_video = {**video}

    manifest = {
        "disclaimer": "Локальный пакет материалов. Не отправляется автоматически во внешние органы.",
        "request_id": rid,
        "organization": request_row.get("organization") or ex.get("organization"),
        "document_number": ex.get("document_number"),
        "address": ex.get("address"),
        "date": ex.get("date"),
        "official_interval": {
            "from": video.get("official_from") or ex.get("time_from"),
            "to": video.get("official_to") or ex.get("time_to"),
        },
        "clip_interval": {
            "from": video.get("clip_from"),
            "to": video.get("clip_to"),
        },
        "camera_id": manifest_video.get("camera_id") or request_row.get("selected_camera_id"),
        "source_recording_id": manifest_video.get("id"),
        "source_path": manifest_video.get("path"),
        "extract_status": manifest_video.get("extract_status"),
        "pad_minutes": manifest_video.get("pad_minutes"),
        "file": copied.relative_to(work).as_posix() if copied else None,
        "sha256": checksum,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "demo": bool(video.get("demo")),
        "selected_video_ids": [v.get("id") for v in (selected_videos or [video])],
        "videos": [
            {
                "id": item.get("id"),
                "camera_id": item.get("camera_id"),
                "date": item.get("date") or ex.get("date"),
                "time_from": item.get("clip_from") or item.get("time_from"),
                "time_to": item.get("clip_to") or item.get("time_to"),
                "file": f"media/{re.sub(r'[^A-Za-z0-9_-]', '_', str(item.get('id') or 'episode'))[:80]}_{Path(str(item.get('extracted_path') or item.get('path') or item.get('media_url') or '')).name}",
            }
            for item in (selected_videos or [video])
        ],
        "snapshot_file": manifest_video.get("snapshot_file"),
        "snapshot_sha256": manifest_video.get("snapshot_sha256"),
        "snapshot_error": manifest_video.get("snapshot_error"),
    }
    (work / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    material_videos = selected_videos or [video]
    for item in material_videos:
        item_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(item.get("id") or "episode"))[:80] or "episode"
        item_url = str(item.get("media_url") or "").lstrip("/")
        item_value = item.get("extracted_path") or item.get("path") or item_url
        item_path = Path(str(item_value))
        item_src = (item_path if item_path.is_absolute() else ROOT / item_path).resolve()
        if not item_src.exists() and item_url:
            served_url = (ROOT / ("data/" + item_url if item_url.startswith("uploads/") else item_url)).resolve()
            if served_url.exists():
                item_src = served_url
        if item_src != src and (not item_src.is_file() or not any(item_src == root or root in item_src.parents for root in allowed)):
            raise FileNotFoundError(f"Файл выбранного эпизода недоступен в разрешённой локальной папке: {item.get('id')}")
        if item_src != src:
            shutil.copy2(item_src, work / "media" / f"{item_id}_{item_src.name}")
        (work / f"{item_id}.txt").write_text(
            "Описание эпизода по данным записи\n"
            f"Обращение: {rid}\nКамера: {item.get('camera_id') or '—'}\n"
            f"Источник: {item.get('source_path') or item.get('path') or '—'}\n"
            f"Дата: {item.get('date') or ex.get('date') or '—'}\n"
            f"Время фрагмента: {item.get('clip_from') or item.get('time_from') or '—'}–{item.get('clip_to') or item.get('time_to') or '—'}\n"
            f"Проверка оператором: подтверждено\n"
            "Автоматические предположения требуют проверки оператором; описание не является правовой квалификацией.\n",
            encoding="utf-8",
        )
    cover = (
        f"Проект сопроводительного документа\n"
        f"Обращение: {rid}\n"
        f"Организация: {manifest['organization'] or '—'}\n"
        f"Адрес: {manifest['address'] or '—'}\n"
        f"Дата: {manifest['date'] or '—'}\n"
        f"Камера: {manifest['camera_id'] or '—'}\n"
        f"Официальный интервал: {manifest['official_interval']}\n"
        f"Фрагмент: {manifest['clip_interval']}\n"
        f"SHA-256: {checksum or '—'}\n"
        f"\nОкончательная выдача — только уполномоченным сотрудником по регламенту.\n"
    )
    (work / "cover_letter.txt").write_text(cover, encoding="utf-8")

    zip_path = EXPORT_DIR / f"{safe_rid}_{stamp}.zip"
    # served via app.mount("/uploads", …/data/uploads)
    return {
        "export_dir": str(work.relative_to(ROOT)).replace("\\", "/"),
        "zip_url": "/uploads/exports/" + zip_path.name,
        "manifest": manifest,
        "_zip_path": str(zip_path),
    }


def _refresh_zip(work: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in work.rglob("*"):
            if path.is_file():
                zf.write(path, arcname=path.relative_to(work).as_posix())


def finalize_export_package(export: dict[str, Any]) -> dict[str, Any]:
    """Refresh editable-package additions into its local ZIP, then return public fields."""
    zip_path = Path(str(export.pop("_zip_path")))
    _refresh_zip(ROOT / str(export["export_dir"]), zip_path)
    return export
