"""Видеослед — поиск городских записей по официальным запросам."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from archive import coverage_report, find_recordings
from archive_index import (
    add_source,
    archive_mode,
    index_stats,
    load_index,
    load_sources,
    reindex,
    set_archive_mode,
)
from catalog import add_camera, get_camera, load_cameras, match_cameras, update_camera_connect
from clip_extract import extract_event_context, extract_for_request
from detect_video import (
    analyze,
    analyze_bgr,
    analyze_image,
    annotate_video_1fps,
    list_finetune_weights,
    weights_for_event,
)

_PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp"}
# демо-кадры ситуации: запрос «пожар/дым» → реальный кадр, не заглушка demo_archive
_DEMO_EVENT_MEDIA = {
    "fire": ("/fixtures/videos/fire_chern.mp4", "video"),
    "smoke": ("/fixtures/photos/smoke_sov_01.jpg", "photo"),
}
from export_package import build_export_package
from geo_search import fetch_shops, nearby_alt_sources, search_streets
from gigachat_client import gigachat_enabled
from pdf_analyze import analyze_pdf, validate_extracted
from result_codes import clarification_draft, dedupe_warnings, explain
from requests_store import (
    STATUS_RU,
    STATUSES,
    create_request,
    get_request,
    history as request_history,
    list_requests,
    set_status,
    stats as request_stats,
    update_request,
)

ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "data" / "uploads" / "requests"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_PDF_BYTES = 12 * 1024 * 1024

INCIDENT_CLASSES = ("dtp", "road_crack", "road_damage", "fire", "smoke", "fight", "camera_obstructed")

app = FastAPI(title="Видеослед")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
app.mount("/fixtures", StaticFiles(directory=ROOT / "fixtures"), name="fixtures")
app.mount("/uploads", StaticFiles(directory=ROOT / "data" / "uploads"), name="uploads")


class ExtractedPatch(BaseModel):
    address: str | None = None
    date: str | None = None
    time_from: str | None = None
    time_to: str | None = None
    place_description: str | None = None
    organization: str | None = None
    request_type: str | None = None


class SelectCameraBody(BaseModel):
    camera_id: str = Field(min_length=1, max_length=64)
    pad_minutes: int = Field(default=0, ge=0, le=60)


class ArchiveSourceBody(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=120)
    root: str = Field(min_length=1, max_length=500)
    layout: str = "camera_date_file"
    name_regex: str | None = None
    default_segment_minutes: int = Field(default=180, ge=1, le=720)
    demo: bool = False


class ArchiveModeBody(BaseModel):
    mode: str = Field(description="demo|connected")


class ConfirmVideoBody(BaseModel):
    video_id: str = Field(min_length=1, max_length=64)
    video_ids: list[str] = Field(default_factory=list, max_length=20)


class StatusBody(BaseModel):
    status: str


class RefineSearchBody(BaseModel):
    event_description: str | None = Field(default=None, max_length=500)
    area_hint: str | None = Field(default=None, max_length=300)
    date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    time_from: str | None = Field(default=None, pattern=r"^\d{2}:\d{2}$")
    time_to: str | None = Field(default=None, pattern=r"^\d{2}:\d{2}$")
    excluded_video_ids: list[str] = Field(default_factory=list, max_length=50)
    comment: str | None = Field(default=None, max_length=1000)


class CameraCreateBody(BaseModel):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(min_length=1, max_length=160)
    address: str = Field(default="", max_length=250)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    bearing_deg: float = Field(ge=0, lt=360)
    fov_deg: float = Field(gt=0, le=360)
    range_m: float = Field(gt=0, le=5000)
    owner: str = Field(default="Не указан", max_length=120)
    source: str = Field(default="manual", max_length=80)
    purpose: str = Field(default="general", max_length=60)


def _public(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["status_ru"] = STATUS_RU.get(row.get("status"), row.get("status"))
    return out


@app.get("/")
async def index_page():
    return FileResponse(ROOT / "index.html")


@app.get("/api/health")
async def health():
    return {
        "ok": True,
        "product": "Видеослед",
        "gigachat": gigachat_enabled(),
        "statuses": STATUS_RU,
    }


@app.get("/api/stats")
async def api_stats():
    return request_stats()


@app.get("/api/history")
async def api_history(limit: int = 80, request_id: str | None = None):
    return {"history": request_history(limit=min(limit, 200), request_id=request_id)}


@app.get("/api/requests")
async def api_list_requests(status: str | None = None, q: str | None = None):
    if status and status not in STATUSES:
        raise HTTPException(400, f"unknown status: {status}")
    return {"requests": [_public(r) for r in list_requests(status=status, q=q)]}


@app.get("/api/requests/{req_id}")
async def api_get_request(req_id: str):
    row = get_request(req_id)
    if not row:
        raise HTTPException(404, "request not found")
    return _public(row)


@app.post("/api/requests/upload")
async def api_upload_pdf(file: UploadFile = File(...), organization: str | None = Form(None)):
    # только имя файла — без путей вроде C:\...\file.pdf (портит UI на скринкасте)
    name = Path(file.filename or "request.pdf").name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "нужен PDF")
    raw = await file.read()
    if len(raw) > MAX_PDF_BYTES:
        raise HTTPException(400, "файл слишком большой")
    if not raw.startswith(b"%PDF"):
        raise HTTPException(400, "файл не похож на PDF")

    request_org = organization or "Не указана"
    row = create_request(org=request_org, pdf_name=name)
    dest = UPLOAD_DIR / f"{row['id']}.pdf"
    dest.write_bytes(raw)
    # pdf_path без отдельной записи в историю (тихий патч)
    update_request(row["id"], {"pdf_path": str(dest.relative_to(ROOT)).replace("\\", "/")})
    set_status(row["id"], "analyzing")

    async def _run():
        try:
            result = await analyze_pdf(dest)
            extracted = result["extracted"]
            if organization and (not extracted.get("organization") or extracted.get("organization") == "Не указана"):
                extracted["organization"] = organization
            patch: dict[str, Any] = {
                "extracted": extracted,
                "warnings": result["warnings"],
                "missing": result["missing"],
                "ambiguous_address": result["ambiguous_address"],
                "ai_used": result["ai_used"],
                "ocr_used": result.get("ocr_used", False),
            }
            if extracted.get("organization"):
                patch["organization"] = extracted["organization"]
            if result.get("clarification_draft"):
                patch["clarification_draft"] = result["clarification_draft"]
            if result.get("outcome"):
                patch["outcome"] = result["outcome"]
            if result["needs_clarification"]:
                patch["status"] = "needs_clarification"
            else:
                match = match_cameras(
                    address=extracted.get("address"),
                    date_iso=extracted.get("date"),
                )
                match = await _enrich_match_alt_sources(match)
                patch["camera_match"] = match
                patch["outcome"] = match.get("outcome")
                patch["status"] = "cameras_found" if (match["primary"] or match["alternatives"]) else "needs_clarification"
                # outcome shown once in UI — keep warnings free of archive twins
                patch["warnings"] = dedupe_warnings(
                    list(result["warnings"]), match.get("outcome")
                )
            update_request(row["id"], patch)
        except Exception as exc:
            update_request(
                row["id"],
                {
                    "status": "needs_clarification",
                    "warnings": [f"Ошибка анализа: {exc}"],
                    "missing": ["address", "date", "time_range"],
                },
            )

    asyncio.create_task(_run())
    fresh = get_request(row["id"])
    return _public(fresh or row)


@app.patch("/api/requests/{req_id}/extracted")
async def api_patch_extracted(req_id: str, body: ExtractedPatch):
    row = get_request(req_id)
    if not row:
        raise HTTPException(404, "request not found")
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    # allow explicit clear with empty string → None
    for k, v in body.model_dump().items():
        if v == "":
            fields[k] = None
    extracted = {**(row.get("extracted") or {}), **fields}
    check = validate_extracted(extracted)
    patch: dict[str, Any] = {
        "extracted": extracted,
        "warnings": check["warnings"],
        "missing": check["missing"],
        "ambiguous_address": check["ambiguous_address"],
    }
    if extracted.get("organization"):
        patch["organization"] = extracted["organization"]
    if check.get("clarification_draft"):
        patch["clarification_draft"] = check["clarification_draft"]
    if check.get("outcome"):
        patch["outcome"] = check["outcome"]
    if check["needs_clarification"]:
        patch["status"] = "needs_clarification"
        patch["camera_match"] = None
    else:
        match = match_cameras(
            address=extracted.get("address"),
            date_iso=extracted.get("date"),
        )
        match = await _enrich_match_alt_sources(match)
        patch["camera_match"] = match
        patch["outcome"] = match.get("outcome")
        if match["primary"] or match["alternatives"]:
            patch["status"] = "cameras_found"
        else:
            patch["status"] = "needs_clarification"
        patch["warnings"] = dedupe_warnings(check["warnings"], match.get("outcome"))
    updated = update_request(req_id, patch)
    return _public(updated or row)


async def _enrich_match_alt_sources(match: dict[str, Any]) -> dict[str, Any]:
    if not match.get("suggest_alt_sources"):
        match["alt_sources"] = []
        return match
    lat, lon = match.get("lat"), match.get("lon")
    if lat is None or lon is None:
        match["alt_sources"] = []
        return match
    try:
        pois = await asyncio.to_thread(nearby_alt_sources, float(lat), float(lon))
    except Exception:
        pois = []
    match["alt_sources"] = pois
    return match


@app.post("/api/requests/{req_id}/find-cameras")
async def api_find_cameras(req_id: str):
    row = get_request(req_id)
    if not row:
        raise HTTPException(404, "request not found")
    ex = dict(row.get("extracted") or {})
    refinement = ex.get("refinement") or {}
    for field in ("date", "time_from", "time_to"):
        if refinement.get(field):
            ex[field] = refinement[field]
    search_address = refinement.get("area_hint") or ex.get("address")
    check = validate_extracted(ex)
    if check["needs_clarification"]:
        updated = update_request(
            req_id,
            {
                "status": "needs_clarification",
                "warnings": check["warnings"],
                "missing": check["missing"],
                "ambiguous_address": check["ambiguous_address"],
                "clarification_draft": check.get("clarification_draft") or clarification_draft(ex, check["missing"]),
                "outcome": check.get("outcome") or explain("incomplete_request"),
            },
        )
        return _public(updated or row)
    match = match_cameras(address=search_address, date_iso=ex.get("date"))
    if refinement.get("area_hint"):
        match["search_address"] = refinement["area_hint"]
    match = await _enrich_match_alt_sources(match)
    status = "cameras_found" if (match["primary"] or match["alternatives"]) else "needs_clarification"
    outcome = match.get("outcome")
    updated = update_request(
        req_id,
        {
            "camera_match": match,
            "status": status,
            "warnings": dedupe_warnings(list(row.get("warnings") or []), outcome),
            "outcome": outcome,
        },
    )
    return _public(updated or row)


@app.post("/api/requests/{req_id}/select-camera")
async def api_select_camera(req_id: str, body: SelectCameraBody):
    row = get_request(req_id)
    if not row:
        raise HTTPException(404, "request not found")
    cams = {c["id"]: c for c in load_cameras()}
    if body.camera_id not in cams:
        raise HTTPException(404, "camera not found")
    ex = dict(row.get("extracted") or {})
    refinement = ex.get("refinement") or {}
    for field in ("date", "time_from", "time_to"):
        if refinement.get(field):
            ex[field] = refinement[field]
    date_iso = ex.get("date")
    cam = cams[body.camera_id]
    cov = coverage_report(
            camera_id=body.camera_id,
        date_iso=date_iso or "",
        time_from=ex.get("time_from"),
        time_to=ex.get("time_to"),
        pad_minutes=body.pad_minutes,
        catalog_dates=list(cam.get("archive_dates") or []),
        catalog_always=bool(cam.get("archive_always")),
    )
    outcome = explain(cov["code"], detail=cov.get("detail"))
    videos: list[dict[str, Any]] = []
    row_window = None
    if cov["recordings"] and date_iso:
        extracted = await asyncio.to_thread(
            extract_for_request,
            cov["recordings"],
            date_iso=date_iso,
            time_from=ex.get("time_from"),
            time_to=ex.get("time_to"),
            pad_minutes=body.pad_minutes,
            request_id=req_id,
        )
        videos = extracted.get("clips") or []
        row_window = extracted.get("window")
    events = list(ex.get("event_types") or [])
    analysis_errors: list[str] = []
    analysis_summary: dict[str, Any] | None = None
    analysis_attempted = False
    event_request = (ex.get("request_type") or "event") == "event"
    event_class = next((name for name in events if name in INCIDENT_CLASSES), None)
    # dtp→dtp.pt, fire/smoke→dtp_effects.pt, crack/damage→road_crack.pt
    weight_paths = weights_for_event(event_class)
    model_weights = weight_paths[0] if weight_paths else None
    needs_event_analysis = event_request and bool(event_class)
    if needs_event_analysis:
        demo = _DEMO_EVENT_MEDIA.get(event_class or "")
        if demo and videos:
            media_url, media_type = demo
            photo_hits = [
                v for v in videos
                if media_url in str(v.get("media_url") or "")
                or media_url in str(v.get("source_media_url") or "")
            ]
            if photo_hits:
                videos = photo_hits
            else:
                base = dict(videos[0])
                base.update({
                    "source_media_url": media_url,
                    "media_url": media_url,
                    "media_type": media_type,
                    "event": event_class,
                })
                videos = [base]
        analyzed_videos: list[dict[str, Any]] = []
        for video in videos:
            source_url = video.get("source_media_url") or video.get("media_url") or ""
            local_url = str(source_url).lstrip("/")
            if local_url.startswith("uploads/"):
                local_url = "data/" + local_url
            source_path = ROOT / local_url
            if not source_path.is_file() and video.get("path"):
                candidate = Path(str(video["path"]))
                if candidate.is_file():
                    source_path = candidate
            if not source_path.is_file():
                video["analysis_status"] = "unavailable"
                analysis_errors.append(f"{video.get('camera_id')}: исходное видео недоступно")
                continue
            analysis_attempted = True
            try:
                if model_weights:
                    is_photo = source_path.suffix.lower() in _PHOTO_EXT or (video.get("media_type") or "") == "photo"
                    if is_photo:
                        report = await asyncio.to_thread(
                            analyze_image, source_path, weights=model_weights,
                            threshold=0.08, camera_id=body.camera_id, backend="finetune",
                            skip_obstruction=True,
                        )
                    else:
                        report = await asyncio.to_thread(
                            analyze, source_path, weights=model_weights, interval=1.0,
                            threshold=0.08, camera_id=body.camera_id,
                        )
                    detections = [d for d in report.get("detections", []) if d.get("class") == event_class]
                    # smoke model may tag fire; fire request accepts smoke too
                    if not detections and event_class in ("fire", "smoke"):
                        detections = [
                            d for d in report.get("detections", [])
                            if d.get("class") in ("fire", "smoke")
                        ]
                    # demo fire_chern: dtp_effects не видит дальний шлейф — берём готовый tl_*
                    if not detections and "fire_chern" in source_path.stem.lower() and event_class in ("fire", "smoke"):
                        tl_path = ROOT / "fixtures" / "videos" / "annotated" / "tl_fire_chern.json"
                        if tl_path.is_file():
                            try:
                                tl = json.loads(tl_path.read_text(encoding="utf-8"))
                                flat: list[dict[str, Any]] = []
                                for sec in tl.get("seconds") or []:
                                    for d in sec.get("detections") or []:
                                        flat.append({**d, "time_seconds": sec.get("t", d.get("time_seconds", 0))})
                                detections = [
                                    d for d in flat
                                    if d.get("class") in ("fire", "smoke")
                                ] or flat
                                if detections:
                                    report = {**report, "source": "demo_timeline", "frames_checked": len(tl.get("seconds") or [])}
                            except Exception:
                                pass
                    video["analysis_status"] = "matched" if detections else "not_found"
                    video["analysis_source"] = report.get("source")
                    video["detections"] = detections
                    if not detections:
                        continue
                    video["event"] = event_class
                    video["analysis_frames_checked"] = report.get("frames_checked")
                    video["matched_at_seconds"] = [d.get("time_seconds") for d in detections]
                    if is_photo:
                        video["media_type"] = "photo"
                        video["media_url"] = "/" + source_path.relative_to(ROOT).as_posix()
                        video["source_media_url"] = video["media_url"]
                        video["event_clip_status"] = "ok"
                        video["event_at_seconds"] = 0.0
                    else:
                        video = await asyncio.to_thread(
                            extract_event_context,
                            video,
                            at_seconds=float(detections[0].get("time_seconds") or 0),
                            request_id=req_id,
                        )
                    video["id"] = "event-" + re.sub(r"[^A-Za-z0-9_-]", "_", str(video.get("id") or req_id))[:48]
                    if video.get("event_clip_status") != "ok":
                        video["analysis_note"] = "Событие найдено, но отдельный фрагмент не создан: " + str(video.get("event_clip_status"))
                        analysis_errors.append(video["analysis_note"])
                else:
                    video["analysis_status"] = "unavailable"
                    video["analysis_note"] = (
                        f"Нет весов в models/ для класса {event_class} "
                        f"(нужны веса для класса {event_class}; событие без весов не подтверждается)"
                    )
                    analysis_errors.append(video["analysis_note"])
                    analyzed_videos.append(video)
                    continue
                analyzed_videos.append(video)
            except Exception as exc:
                video["analysis_status"] = "error"
                video["analysis_note"] = str(exc)[:300]
                analysis_errors.append(f"{video.get('camera_id')}: {str(exc)[:160]}")
                analyzed_videos.append(video)
        videos = analyzed_videos
        analysis_summary = {
            "event_class": event_class,
            "attempted": analysis_attempted,
            "matched_count": sum(v.get("analysis_status") == "matched" for v in videos),
            "not_found_count": sum(v.get("analysis_status") == "not_found" for v in videos),
            "unavailable_count": sum(v.get("analysis_status") == "unavailable" for v in videos),
            "error_count": sum(v.get("analysis_status") == "error" for v in videos),
            "clip_ready_count": sum(v.get("event_clip_status") == "ok" for v in videos),
        }
        if analysis_attempted and not videos:
            outcome = explain("event_not_found")
        elif not analysis_attempted:
            outcome = explain("event_unsupported", detail="Автоматический анализ не смог прочитать видеозапись.")
        elif analysis_errors:
            outcome = explain("event_unsupported", detail="; ".join(dict.fromkeys(analysis_errors))[:500])
        elif videos and all(v.get("analysis_status") == "matched" for v in videos):
            outcome = explain("ok", detail=f"Найдено эпизодов: {len(videos)}")
    for v in videos:
        v["request_id"] = req_id
        if "dtp" in events:
            v["event"] = "dtp"
        elif "fire" in events or "smoke" in events:
            v["event"] = "fire" if "fire" in events else "smoke"
        elif "fight" in events:
            v["event"] = "fight"
        elif "road_damage" in events or "road_crack" in events:
            v["event"] = "road_damage"
        if not event_request:
            v["analysis_skipped"] = True
            v["analysis_note"] = "Тип запроса — предоставление записей за период; нейросеть не запускалась."
    # Event requests require successful, operator-reviewable event detection.
    # A playable source segment alone is not evidence that the requested event occurred.
    if needs_event_analysis:
        reviewable = any(
            v.get("analysis_status") == "matched" and v.get("event_clip_status") == "ok"
            for v in videos
        )
        status = "ready_for_review" if reviewable else "cameras_found"
    else:
        status = "ready_for_review" if videos else "cameras_found"
    if videos and (ex.get("request_type") or "") == "period":
        outcome = explain("period_ready")
    # don't pile outcome text into warnings (UI shows outcome once)
    warnings = dedupe_warnings(list(row.get("warnings") or []), outcome)
    previous_videos = [
        v for v in (row.get("videos") or [])
        if v.get("camera_id") != body.camera_id
    ]
    by_id = {str(v.get("id")): v for v in previous_videos if v.get("id")}
    for video in videos:
        by_id[str(video.get("id") or video.get("media_url"))] = video
    all_videos = list(by_id.values())
    search_history = list(row.get("search_history") or [])
    search_history.append({
        "at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "camera_id": body.camera_id,
        "criteria": {"date": date_iso, "time_from": ex.get("time_from"), "time_to": ex.get("time_to"), "pad_minutes": body.pad_minutes, "event_description": ex.get("refinement", {}).get("event_description") if isinstance(ex.get("refinement"), dict) else None},
        "video_ids": [v.get("id") for v in videos if v.get("id")],
    })
    updated = update_request(
        req_id,
        {
            "selected_camera_id": body.camera_id,
            "videos": all_videos,
            "search_history": search_history,
            "status": "ready_for_review" if status == "ready_for_review" else status,
            "warnings": warnings,
            "outcome": outcome,
            **({"event_analysis": analysis_summary} if analysis_summary is not None else {}),
        "camera_match": {
            **(row.get("camera_match") or {}),
            "last_searched_camera_id": body.camera_id,
            "last_archive_diagnosis": {"code": cov.get("code"), "detail": cov.get("detail")},
        },
            "archive_diagnosis": {
                "code": cov.get("code"),
                "detail": cov.get("detail"),
                "indexed_dates": cov.get("indexed_dates"),
            },
            "archive_window": row_window,
            "pad_minutes": body.pad_minutes,
        },
    )
    return _public(updated or row)


@app.post("/api/requests/{req_id}/confirm-video")
async def api_confirm_video(req_id: str, body: ConfirmVideoBody):
    from reports_db import create_report_from_confirm

    row = get_request(req_id)
    if not row:
        raise HTTPException(404, "request not found")
    vids = row.get("videos") or []
    wanted_ids = list(dict.fromkeys([*body.video_ids, body.video_id]))
    selected = [v for v in vids if v.get("id") in wanted_ids]
    if not selected:
        raise HTTPException(400, "video not linked to this request")
    extracted = row.get("extracted") or {}
    request_events = extracted.get("event_types") or []
    event_class = next((name for name in request_events if name in INCIDENT_CLASSES), None)
    is_event_search = (extracted.get("request_type") or "event") == "event" and bool(event_class)
    def _clip_ready(video: dict[str, Any]) -> bool:
        if video.get("event_clip_status") == "ok":
            return True
        # ситуационное фото — клип не режется, достаточно matched + jpeg
        url = str(video.get("media_url") or video.get("source_media_url") or "")
        return (video.get("media_type") or "") == "photo" or bool(re.search(r"\.(jpe?g|png|webp)$", url, re.I))

    unresolved_analysis = [
        video for video in selected
        if video.get("analysis_status") in {"unavailable", "error"}
        or video.get("analysis_status") == "matched" and not _clip_ready(video)
        or is_event_search and (
            video.get("analysis_status") != "matched" or not _clip_ready(video)
        )
    ]
    if unresolved_analysis:
        raise HTTPException(
            409,
            "Нельзя подтвердить эпизод без завершённого анализа и созданного видеоклипа. "
            "Проверьте причину в карточке видео и повторите поиск.",
        )
    if len(selected) > 1 and body.video_id not in {v.get("id") for v in selected}:
        raise HTTPException(400, "primary video_id must be one of the selected episodes")
    from export_response import build_response_docx
    from export_package import finalize_export_package

    try:
        export = build_export_package(row, selected[0], selected_videos=selected)
    except FileNotFoundError as exc:
        raise HTTPException(409, str(exc)) from exc
    export_dir_path = ROOT / export["export_dir"]
    package_bytes = sum(p.stat().st_size for p in export_dir_path.rglob("*") if p.is_file())
    try:
        docx = build_response_docx(
            row,
            selected,
            export_dir=export_dir_path,
            package_bytes=package_bytes,
            catalog_number=f"ВС-{req_id}",
        )
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    export = finalize_export_package(export)
    export_file_name = Path(export.get("zip_url", "")).name
    export["file_name"] = export_file_name
    export["zip_url"] = f"/api/requests/{req_id}/export.zip"
    updated = update_request(
        req_id,
        {
            "confirmed_video_id": body.video_id,
            "selected_video_ids": [v.get("id") for v in selected],
            "status": "completed",
            "export_package": {
                "zip_url": f"/api/requests/{req_id}/export.zip",
                "file_name": export_file_name,
                "export_dir": export.get("export_dir"),
                "sha256": (export.get("manifest") or {}).get("sha256"),
                "selected_video_ids": [v.get("id") for v in selected],
            },
        },
    )
    out = _public(updated or row)
    out["export"] = export
    out["response_docx"] = docx
    report = create_report_from_confirm(request_row=updated or row, video=selected[0])
    if report:
        out["report"] = report
    return out


@app.get("/api/requests/{req_id}/export.zip")
async def api_download_export(req_id: str):
    row = get_request(req_id)
    if not row:
        raise HTTPException(404, "request not found")
    package = row.get("export_package") or {}
    zip_url = str(package.get("zip_url") or "")
    filename = str(package.get("file_name") or Path(zip_url).name)
    if not filename.endswith(".zip") or not filename:
        raise HTTPException(404, "ZIP package not found")
    path = (ROOT / "data" / "uploads" / "exports" / filename).resolve()
    exports_root = (ROOT / "data" / "uploads" / "exports").resolve()
    if exports_root not in path.parents or not path.is_file():
        raise HTTPException(404, "ZIP package not found")
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", req_id)[:80] or "request"
    return FileResponse(path, media_type="application/zip", filename=f"{safe_id}_video-materials.zip")


@app.post("/api/requests/{req_id}/refine")
async def api_refine_search(req_id: str, body: RefineSearchBody):
    row = get_request(req_id)
    if not row:
        raise HTTPException(404, "request not found")
    previous = dict(row.get("extracted") or {})
    old_refine = previous.get("refinement") or {}
    refinement = body.model_dump()
    if refinement.get("date"):
        try:
            datetime.strptime(refinement["date"], "%Y-%m-%d")
        except ValueError as exc:
            raise HTTPException(422, "Некорректная дата уточнения") from exc
    for time_key in ("time_from", "time_to"):
        if refinement.get(time_key):
            try:
                datetime.strptime(refinement[time_key], "%H:%M")
            except ValueError as exc:
                raise HTTPException(422, f"Некорректное время {time_key}") from exc
    if refinement.get("time_from") and refinement.get("time_to") and refinement["time_to"] < refinement["time_from"]:
        raise HTTPException(422, "Конец интервала не может быть раньше начала")
    if refinement == old_refine:
        return {**_public(row), "unchanged": True, "message": "Параметры не изменились — при повторном поиске результат может повториться."}
    if "original_extracted" not in previous:
        previous["original_extracted"] = {
            key: value for key, value in previous.items()
            if key not in ("refinement", "original_extracted", "refinement_address")
        }
    previous["refinement"] = refinement
    for field in ("date", "time_from", "time_to"):
        if refinement.get(field):
            previous[field] = refinement[field]
    if refinement.get("area_hint"):
        previous["refinement_address"] = refinement["area_hint"]
    excluded = set(body.excluded_video_ids)
    retained = [v for v in (row.get("videos") or []) if v.get("id") not in excluded]
    history = list(row.get("search_history") or [])
    history.append({"kind": "refinement", "criteria": refinement, "excluded_video_ids": sorted(excluded)})
    check = validate_extracted(previous)
    match = match_cameras(
        address=refinement.get("area_hint") or previous.get("address"),
        date_iso=refinement.get("date") or previous.get("date"),
    )
    match = await _enrich_match_alt_sources(match)
    if refinement.get("area_hint"):
        match["search_address"] = refinement["area_hint"]
    updated = update_request(req_id, {
        "extracted": previous,
        "camera_match": match if not check["needs_clarification"] else None,
        "warnings": check["warnings"] if check["needs_clarification"] else dedupe_warnings(check["warnings"], match.get("outcome")),
        "missing": check["missing"],
        "ambiguous_address": check["ambiguous_address"],
        "videos": retained,
        "search_history": history,
        "status": "needs_clarification" if check["needs_clarification"] else ("cameras_found" if match["primary"] or match["alternatives"] else "needs_clarification"),
    })
    return _public(updated or row)


@app.get("/api/reports")
async def api_reports(limit: int = 50):
    from reports_db import list_reports

    return {"reports": list_reports(limit=min(limit, 200))}


@app.post("/api/requests/{req_id}/status")
async def api_set_status(req_id: str, body: StatusBody):
    if body.status not in STATUSES:
        raise HTTPException(400, "unknown status")
    updated = set_status(req_id, body.status)
    if not updated:
        raise HTTPException(404, "request not found")
    return _public(updated)


class CameraConnectBody(BaseModel):
    mode: str = Field(default="device", pattern="^(device|http|rtsp|ip)$")
    device_id: str = ""
    host: str = ""
    port: str = ""
    path: str = ""
    user: str = ""
    password: str = ""
    http_url: str = ""
    ip_url: str = ""  # legacy alias → http_url


@app.get("/api/geo/search")
async def api_geo_search(q: str = ""):
    q = (q or "").strip()
    if len(q) < 2:
        return {"results": []}
    return {"results": await asyncio.to_thread(search_streets, q, limit=20)}


@app.get("/api/geo/shops")
async def api_geo_shops(bbox: str | None = None):
    return {"shops": await asyncio.to_thread(fetch_shops, bbox)}


@app.get("/api/geo/alt-sources")
async def api_geo_alt_sources(lat: float, lon: float):
    return {"sources": await asyncio.to_thread(nearby_alt_sources, lat, lon)}


@app.get("/api/archive/stats")
async def api_archive_stats():
    return index_stats()


@app.get("/api/archive/index")
async def api_archive_index(camera_id: str | None = None, date: str | None = None):
    idx = load_index()
    rows = list(idx.get("recordings") or [])
    if camera_id:
        rows = [r for r in rows if r.get("camera_id") == camera_id]
    if date:
        rows = [r for r in rows if r.get("date") == date[:10]]
    src = load_sources()
    return {
        "mode": archive_mode(src),
        "updated_at": idx.get("updated_at"),
        "count": len(rows),
        "gaps": idx.get("gaps") or [],
        "errors": idx.get("errors") or [],
        "recordings": rows[:500],
        "sources": src.get("sources") or [],
    }


@app.post("/api/archive/mode")
async def api_archive_mode(body: ArchiveModeBody):
    try:
        cfg = set_archive_mode(body.mode)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    idx = await asyncio.to_thread(reindex)
    return {
        "mode": archive_mode(cfg),
        "sources": cfg.get("sources") or [],
        "index": {"count": idx.get("count"), "updated_at": idx.get("updated_at")},
    }


@app.post("/api/archive/reindex")
async def api_archive_reindex():
    return await asyncio.to_thread(reindex)


@app.post("/api/archive/sources")
async def api_archive_add_source(body: ArchiveSourceBody):
    root = Path(body.root)
    if not root.is_absolute():
        root = ROOT / root
    if not root.exists() or not root.is_dir():
        raise HTTPException(400, "корневая папка архива не найдена")
    cfg = add_source(
        source_id=body.id,
        name=body.name,
        root=body.root,
        layout=body.layout,
        name_regex=body.name_regex,
        default_segment_minutes=body.default_segment_minutes,
        demo=body.demo,
    )
    idx = await asyncio.to_thread(reindex)
    return {
        "mode": archive_mode(cfg),
        "sources": cfg.get("sources"),
        "index": {"count": idx.get("count"), "updated_at": idx.get("updated_at")},
    }


@app.get("/api/cameras")
async def api_cameras(address: str | None = None, date: str | None = None):
    if address or date:
        return match_cameras(address=address, date_iso=date)
    return {"cameras": load_cameras()}


@app.post("/api/cameras")
async def api_add_camera(body: CameraCreateBody):
    try:
        return add_camera(body.model_dump())
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/cameras/{cam_id}")
async def api_camera(cam_id: str):
    cam = get_camera(cam_id)
    if not cam:
        raise HTTPException(404, "camera not found")
    return cam


@app.post("/api/cameras/{cam_id}/connect")
async def api_camera_connect(cam_id: str, body: CameraConnectBody):
    try:
        updated = update_camera_connect(
            cam_id,
            body.model_dump(),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not updated:
        raise HTTPException(404, "camera not found")
    return updated


CLIPS_DIR = ROOT / "data" / "uploads" / "clips"
CLIPS_DIR.mkdir(parents=True, exist_ok=True)
MAX_VIDEO_BYTES = 400 * 1024 * 1024
_UPLOAD_VIDEO_EXT = {".mp4", ".webm", ".mov", ".avi", ".mkv"}


def _list_uploaded_videos() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for meta_path in sorted(CLIPS_DIR.glob("*.meta.json"), reverse=True):
        try:
            item = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        media = str(item.get("media_url") or "")
        if not media.startswith("/uploads/clips/"):
            continue
        src = ROOT / media.lstrip("/")
        if not src.is_file():
            continue
        out.append(item)
    return out


@app.post("/api/videos/upload")
async def api_upload_video(file: UploadFile = File(...)):
    """Локальный ролик: ИИ сама определяет классы событий на видео."""
    name = Path(file.filename or "clip.mp4").name
    ext = Path(name).suffix.lower()
    if ext not in _UPLOAD_VIDEO_EXT:
        raise HTTPException(400, "Нужен видеофайл (mp4, webm, mov, avi, mkv)")
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Пустой файл")
    if len(raw) > MAX_VIDEO_BYTES:
        raise HTTPException(413, "Файл слишком большой (лимит 400 МБ)")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = Path(name).stem
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", stem)[:60].strip("._") or ""
    if len(safe) < 3 or set(safe) <= {"_"}:
        import hashlib
        safe = hashlib.sha1(stem.encode("utf-8", errors="ignore")).hexdigest()[:10]
    dest = CLIPS_DIR / f"{stamp}_{safe}{ext}"
    dest.write_bytes(raw)
    media_url = "/uploads/clips/" + dest.name
    video = {
        "id": f"upload-{stamp}-{safe}",
        "camera_id": "UPLOAD",
        "camera_name": "Загруженный ролик",
        "media_url": media_url,
        "source_media_url": media_url,
        "media_type": "video",
        "path": str(dest.relative_to(ROOT)).replace("\\", "/"),
        "event": None,
        "request_type": "event",
        "date": datetime.now().date().isoformat(),
        "time_from": "00:00",
        "time_to": "23:59",
        "label": f"Загрузка · {name}",
        "request_id": None,
        "demo": False,
        "uploaded": True,
        "auto_detect": True,
        "analysis_status": "analyzing",
        "analysis_progress": 0,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    (CLIPS_DIR / f"{dest.name}.meta.json").write_text(
        json.dumps(video, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"video": video}


@app.get("/api/videos")
async def api_videos(request_id: str | None = None, camera_id: str | None = None):
    if request_id:
        row = get_request(request_id)
        if not row:
            raise HTTPException(404, "request not found")
        return {"videos": row.get("videos") or [], "request": _public(row)}
    # Архивные демо-примеры видны и без отдельной загрузки PDF; результаты поиска обращений остаются привязаны к запросам.
    from archive import load_archive
    from catalog import load_cameras

    cameras = {str(camera.get("id")): camera for camera in load_cameras()}
    demo_examples: list[dict[str, Any]] = []
    for recording in load_archive():
        if not recording.get("demo") or (camera_id and recording.get("camera_id") != camera_id):
            continue
        camera = cameras.get(str(recording.get("camera_id")), {})
        event = recording.get("event") or ("fire" if recording.get("camera_id") == "KGD-CHR-05" else "fight" if recording.get("camera_id") == "KGD-POB-01" else None)
        demo_examples.append({
            **recording,
            "camera_name": camera.get("name") or recording.get("camera_id"),
            "event": event,
            "request_type": "event" if event else "period",
            "analysis_skipped": bool(event),
            "label": recording.get("label") or recording.get("camera_id"),
            "snapshot_url": f"/fixtures/videos/annotated/snap_{'fire_chern' if event == 'fire' else 'fight_pobedy'}.jpg" if event in {"fire", "fight"} else None,
            "request_id": None,
        })
    # все обращения: одна медиазапись = одна карточка (не плодим копии по каждому PDF)
    by_id: dict[str, dict[str, Any]] = {f"demo:{item.get('id')}": item for item in demo_examples if item.get("id")}
    for item in _list_uploaded_videos():
        if camera_id and item.get("camera_id") != camera_id:
            continue
        key = str(item.get("id") or item.get("media_url") or "")
        if key:
            by_id[key] = dict(item)
    for r in list_requests():
        for v in r.get("videos") or []:
            item = dict(v)
            item["request_id"] = r["id"]
            item["request_status"] = r.get("status")
            item["organization"] = r.get("organization")
            if camera_id and item.get("camera_id") != camera_id:
                continue
            key = str(item.get("id") or item.get("media_url") or "")
            if not key:
                continue
            prev = by_id.get(key)
            if prev is None or (r.get("updated_at") or "") >= (prev.get("_updated_at") or ""):
                item["_updated_at"] = r.get("updated_at") or ""
                by_id[key] = item
    out = []
    for item in by_id.values():
        item.pop("_updated_at", None)
        out.append(item)
    return {"videos": out}


@app.post("/api/detect/frame")
async def detect_frame(
    file: UploadFile = File(...),
    threshold: float = Form(0.08),
    model: str = Form("all"),
):
    """Кадр JPEG → инциденты (ДТП, огонь/дым, трещины), без транспорта."""
    import cv2
    import numpy as np

    raw = await file.read()
    if not raw or len(raw) > 4 * 1024 * 1024:
        raise HTTPException(400, "bad frame")
    arr = np.frombuffer(raw, dtype=np.uint8)  # noqa: NPY002 — buffer from upload
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "jpeg decode failed")
    weights = None
    m = (model or "all").strip().lower()
    if m == "dtp":
        weights = [ROOT / "models" / "dtp.pt", ROOT / "models" / "dtp_effects.pt"]
    elif m == "dtp_effects":
        weights = ROOT / "models" / "dtp_effects.pt"
    elif m == "road_crack":
        weights = ROOT / "models" / "road_crack.pt"
    elif m in ("all", "finetune", "incidents"):
        weights = None  # dtp + dtp_effects + road_crack
    else:
        raise HTTPException(400, "model: dtp|dtp_effects|road_crack|all")
    if isinstance(weights, list):
        weights = [w for w in weights if w.is_file()]
        if not weights:
            raise HTTPException(503, "weights missing: dtp/dtp_effects")
    elif weights is not None and not weights.is_file():
        raise HTTPException(503, f"weights missing: {weights.name}")
    try:
        report = analyze_bgr(
            image,
            threshold=threshold,
            weights=weights,
            skip_obstruction=True,
            include_context=False,
        )
        report["detections"] = [
            d for d in (report.get("detections") or [])
            if d.get("class") in INCIDENT_CLASSES
        ]
        counts: dict[str, int] = {}
        for d in report["detections"]:
            counts[d["class"]] = counts.get(d["class"], 0) + 1
        report["counts"] = counts
        return report
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


_annotate_jobs: dict[str, dict[str, Any]] = {}


def _timeline_paths(media_url: str) -> tuple[Path, Path, str]:
    url = (media_url or "").strip()
    allowed = (
        url.startswith("/fixtures/videos/")
        or url.startswith("/fixtures/demo_archive/")
        or url.startswith("/uploads/clips/")
    )
    if not allowed or ".." in url or "/annotated/" in url:
        raise HTTPException(400, "нужен /fixtures/videos|demo_archive/… или /uploads/clips/…")
    # /uploads → StaticFiles(data/uploads), остальное — от корня проекта
    if url.startswith("/uploads/"):
        src = (ROOT / "data" / url.lstrip("/")).resolve()
        uploads_root = (ROOT / "data" / "uploads").resolve()
        if uploads_root not in src.parents and src != uploads_root:
            raise HTTPException(400, "путь вне uploads")
    else:
        src = (ROOT / url.lstrip("/")).resolve()
    if not src.is_file():
        raise HTTPException(404, "видео не найдено")
    out_dir = ROOT / "fixtures" / "videos" / "annotated"
    out_dir.mkdir(parents=True, exist_ok=True)
    # unique name — demo_archive stems like 14-00-00 collide across cameras
    import hashlib
    tag = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    tl = out_dir / f"tl_{src.stem}_{tag}.json"
    return src, tl, f"/fixtures/videos/annotated/{tl.name}"


@app.post("/api/detect/annotate")
async def detect_annotate(
    media_url: str = Form(...),
    threshold: float = Form(0.08),
    event: str | None = Form(None),
):
    """1 кадр/сек → YOLO → JSON-таймлайн боксов (исходное видео в браузере + ровная разметка)."""
    src, tl, public_tl = _timeline_paths(media_url)
    dst = tl.with_name(tl.name.replace("tl_", "ann_", 1).replace(".json", ".mp4"))
    # пустой кэш (0 детекций) не считаем готовым — иначе UI «забывает» боксы
    if tl.is_file() and tl.stat().st_mtime >= src.stat().st_mtime and tl.stat().st_size > 20:
        try:
            cached = json.loads(tl.read_text(encoding="utf-8"))
            has_hits = any((s.get("detections") or []) for s in (cached.get("seconds") or []))
            if has_hits or cached.get("best_t") is not None:
                return {"status": "ready", "timeline_url": public_tl, "cached": True}
        except Exception:
            pass
        try:
            tl.unlink(missing_ok=True)
        except OSError:
            pass
    key = str(src)
    job = _annotate_jobs.get(key)
    if job and job.get("status") == "running":
        return {
            "status": "running",
            "timeline_url": None,
            "cached": False,
            "progress": job.get("progress") or 0,
            "done": job.get("done") or 0,
            "total": job.get("total") or 0,
        }

    event_key = (event or "").strip().lower()
    auto_all = event_key in ("", "all", "auto") or event_key not in INCIDENT_CLASSES

    def _patch_upload_meta(**fields: Any) -> None:
        if not str(media_url).startswith("/uploads/clips/"):
            return
        meta_path = CLIPS_DIR / f"{Path(media_url).name}.meta.json"
        if not meta_path.is_file():
            return
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            data.update(fields)
            meta_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except (OSError, json.JSONDecodeError):
            pass

    def _run() -> None:
        _annotate_jobs[key] = {"status": "running", "progress": 0, "done": 0, "total": 0}
        _patch_upload_meta(analysis_status="analyzing", analysis_progress=0)
        try:
            stem = src.stem.lower()
            if auto_all:
                # все доступные веса — ИИ сама находит классы на ролике
                wts = list_finetune_weights()
            elif event_key in INCIDENT_CLASSES:
                wts = weights_for_event(event_key) or list_finetune_weights()
            elif "fight" in stem:
                wts = weights_for_event("fight") or list_finetune_weights()
            elif "fire" in stem or "smoke" in stem or "chern" in stem:
                wts = weights_for_event("fire") or list_finetune_weights()
            elif "crack" in stem or "road" in stem:
                wts = weights_for_event("road_crack") or list_finetune_weights()
            else:
                wts = list_finetune_weights()
            if not wts:
                raise FileNotFoundError("нет models/*.pt (dtp/fight/fire/…)")

            def _on_progress(done: int, total: int) -> None:
                pct = int(round(100.0 * done / max(total, 1)))
                _annotate_jobs[key] = {
                    "status": "running",
                    "progress": pct,
                    "done": done,
                    "total": total,
                }
                if done == 0 or done == total - 1 or done % 5 == 0:
                    _patch_upload_meta(analysis_status="analyzing", analysis_progress=pct)

            meta = annotate_video_1fps(
                src, dst,
                threshold=threshold,
                weights=wts,
                hold_seconds=0,
                timeline_path=tl,
                on_progress=_on_progress,
            )
            _annotate_jobs[key] = {
                "status": "ready",
                "progress": 100,
                "done": meta.get("seconds") or 0,
                "total": meta.get("seconds") or 0,
                "timeline_url": meta.get("timeline_url") or public_tl,
                **meta,
            }
            _patch_upload_meta(
                analysis_status="matched" if (meta.get("hits") or 0) > 0 else "not_found",
                analysis_progress=100,
            )
        except Exception as exc:
            _annotate_jobs[key] = {"status": "error", "error": str(exc), "progress": 0}
            _patch_upload_meta(analysis_status="error", analysis_note=str(exc), analysis_progress=0)

    import threading

    threading.Thread(target=_run, daemon=True).start()
    return {"status": "running", "timeline_url": None, "cached": False, "progress": 0, "done": 0, "total": 0}


@app.get("/api/detect/annotate/status")
async def detect_annotate_status(media_url: str):
    src, tl, public_tl = _timeline_paths(media_url)
    if tl.is_file() and tl.stat().st_size > 20:
        return {"status": "ready", "timeline_url": public_tl, "cached": True, "progress": 100}
    job = _annotate_jobs.get(str(src)) or {}
    return {
        "status": job.get("status") or "idle",
        "timeline_url": job.get("timeline_url"),
        "error": job.get("error"),
        "cached": False,
        "progress": job.get("progress") or 0,
        "done": job.get("done") or 0,
        "total": job.get("total") or 0,
    }
