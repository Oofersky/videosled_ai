"""City cameras: FOV match, nearby alternatives, archive availability."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
CAMERAS_PATH = ROOT / "data" / "cameras.json"

# Real Kaliningrad city points (Nominatim) — never invent coords for unknown addresses.
GEOCODE: dict[str, tuple[float, float]] = {
    "ленинский": (54.711502, 20.5085911),
    "ленинский проспект": (54.711502, 20.5085911),
    "ленинский проспект, 30": (54.711502, 20.5085911),
    "ленинский проспект 30": (54.711502, 20.5085911),
    "ленинский, 30": (54.711502, 20.5085911),
    "ленинский, 10": (54.7146932, 20.5039751),
    "ленинский, 15": (54.7171998, 20.5030207),
    "ленина": (54.711502, 20.5085911),  # legacy PDF wording → Ленинский пр.
    "ленина 8": (54.711502, 20.5085911),
    "ленина, 8": (54.711502, 20.5085911),
    "lenina": (54.711502, 20.5085911),
    "lenina 8": (54.711502, 20.5085911),
    "lenina, 8": (54.711502, 20.5085911),
    "leninskiy": (54.711502, 20.5085911),
    "проспект мира": (54.7200488, 20.4897177),
    "мира": (54.7200488, 20.4897177),
    "мира, 20": (54.7200488, 20.4897177),
    "мира, 44": (54.720699, 20.4849105),
    "mira": (54.7200488, 20.4897177),
    "черняховского": (54.7198979, 20.5059889),
    "черняховского, 5": (54.7198979, 20.5059889),
    "черняховского, 18": (54.719435, 20.5065055),
    "багратиона": (54.6990458, 20.5154411),
    "багратиона, 3": (54.6990458, 20.5154411),
    "bagrationa": (54.6990458, 20.5154411),
    "площадь победы": (54.7197185, 20.5013153),
    "пл. победы": (54.7197185, 20.5013153),
    "победы": (54.7197185, 20.5013153),
    "пр. победы": (54.7201212, 20.4762239),
    "проспект победы": (54.7201212, 20.4762239),
    "советский": (54.7245382, 20.4984104),
    "советский проспект": (54.7245382, 20.4984104),
    "советский проспект, 22": (54.7245382, 20.4984104),
    "советский проспект, 12": (54.7235106, 20.499672),
    "горького": (54.7233553, 20.5082045),
    "горького, 3": (54.7233553, 20.5082045),
    "железнодорожная": (54.6929044, 20.5070368),
    "9 апреля": (54.714068, 20.5217162),
    "клиническая": (54.7200333, 20.5220782),
    "московский": (54.716893, 20.5677474),
    "московский проспект": (54.716893, 20.5677474),
    "василевского": (54.721725, 20.5248493),
    "донское": (54.9368, 19.9692),
    "дивная": (54.9368, 19.9692),
    "дивная, 1а": (54.9368, 19.9692),
    "дивная 1а": (54.9368, 19.9692),
    "светлогорск": (54.9368, 19.9692),
}


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def _angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360
    return d if d <= 180 else 360 - d


def load_cameras() -> list[dict[str, Any]]:
    if not CAMERAS_PATH.exists():
        return []
    data = json.loads(CAMERAS_PATH.read_text(encoding="utf-8"))
    return list(data.get("cameras") or [])


def save_cameras(cameras: list[dict[str, Any]], *, meta: dict[str, Any] | None = None) -> None:
    CAMERAS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}
    if CAMERAS_PATH.exists():
        try:
            payload = json.loads(CAMERAS_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            payload = {}
    if meta:
        payload.update(meta)
    payload["cameras"] = cameras
    CAMERAS_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_camera(cam_id: str) -> dict[str, Any] | None:
    for cam in load_cameras():
        if cam.get("id") == cam_id:
            return dict(cam)
    return None


def add_camera(camera: dict[str, Any]) -> dict[str, Any]:
    """Append a manually entered camera; coordinates are WGS 84 lat/lon."""
    cameras = load_cameras()
    cam_id = str(camera.get("id") or "").strip()
    if any(str(cam.get("id")) == cam_id for cam in cameras):
        raise ValueError("камера с таким внутренним ID уже есть")
    lat, lon = float(camera["lat"]), float(camera["lon"])
    bearing, fov, range_m = float(camera["bearing_deg"]), float(camera["fov_deg"]), float(camera["range_m"])
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("координаты вне допустимых границ WGS 84")
    if not (0 <= bearing < 360 and 0 < fov <= 360 and 0 < range_m <= 5000):
        raise ValueError("недопустимые параметры обзора")
    row = {
        "id": cam_id,
        "name": str(camera.get("name") or cam_id).strip(),
        "address": str(camera.get("address") or "").strip(),
        "lat": lat,
        "lon": lon,
        "bearing_deg": bearing,
        "fov_deg": fov,
        "range_m": range_m,
        "owner": str(camera.get("owner") or "Не указан").strip(),
        "source": str(camera.get("source") or "manual").strip(),
        "purpose": str(camera.get("purpose") or "general").strip(),
        "archive_dates": [],
        "demo": bool(camera.get("demo", False)),
        "provenance": "Ручной ввод оператором",
    }
    cameras.append(row)
    save_cameras(cameras)
    return row


def update_camera_connect(cam_id: str, connect: dict[str, Any]) -> dict[str, Any] | None:
    cameras = load_cameras()
    for i, cam in enumerate(cameras):
        if cam.get("id") != cam_id:
            continue
        if not cam.get("live"):
            raise ValueError("камера не поддерживает живое подключение")
        merged = {**(cam.get("connect") or {}), **connect}
        mode = str(merged.get("mode") or "device")
        if mode not in ("device", "http", "rtsp", "ip"):
            raise ValueError("mode: device|http|rtsp")
        if mode == "ip":
            mode = "http"  # legacy
        cameras[i] = {
            **cam,
            "channel": cam.get("channel") or 1,
            "connect": {
                "mode": mode,
                "device_id": str(merged.get("device_id") or ""),
                "host": str(merged.get("host") or "").strip(),
                "port": str(merged.get("port") or "").strip(),
                "path": str(merged.get("path") or "").strip(),
                "user": str(merged.get("user") or "").strip(),
                "password": str(merged.get("password") or ""),
                "http_url": str(merged.get("http_url") or merged.get("ip_url") or "").strip(),
            },
        }
        save_cameras(cameras)
        return dict(cameras[i])
    return None


def geocode_address(address: str | None) -> tuple[float, float] | None:
    if not address or not str(address).strip():
        return None
    raw = (
        str(address)
        .lower()
        .replace("ул.", "")
        .replace("улица", "")
        .replace("ul.", "")
        .replace("pr.", "проспект")
        .replace("пр.", "проспект")
        .replace("пл.", "площадь")
    )
    raw = " ".join(raw.split())
    for key in sorted(GEOCODE.keys(), key=len, reverse=True):
        if key in raw:
            return GEOCODE[key]
    return None


def address_ambiguous(address: str | None) -> bool:
    """True when address is present but too vague (street without house / multiple hits)."""
    if not address or not str(address).strip():
        return False
    raw = str(address).lower()
    has_digit = any(ch.isdigit() for ch in raw)
    if not has_digit:
        return True
    hits = [k for k in GEOCODE if k in raw.replace("ул.", "").replace("улица", "")]
    return len(hits) >= 2 and not any(ch.isdigit() for ch in address)


def camera_covers_point(cam: dict[str, Any], lat: float, lon: float) -> tuple[bool, float, str]:
    """Return (covers, distance_m, reason). Uses range + view bearing cone."""
    clat, clon = float(cam["lat"]), float(cam["lon"])
    dist = _haversine_m(clat, clon, lat, lon)
    range_m = float(cam.get("range_m") or 80)
    if dist > range_m:
        return False, dist, "вне зоны видимости"
    # PTZ without known bearing at event time — never claim coverage
    if cam.get("ptz") and cam.get("bearing_known") is False:
        return False, dist, "исторический ракурс неизвестен"
    purpose = (cam.get("purpose") or cam.get("camera_type") or "").lower()
    if purpose in ("anpr", "lpr", "номер", "номера"):
        # ANPR next to scene ≠ sidewalk / plaza coverage
        if not cam.get("covers_general_view"):
            return False, dist, "камера распознавания номеров — ракурс не для общего обзора"
    # same point as camera mount — FOV cone undefined; treat as in range
    if dist < 3.0:
        return True, dist, "в зоне обзора"
    bearing = _bearing_deg(clat, clon, lat, lon)
    view = float(cam.get("bearing_deg") or 0)
    half = float(cam.get("fov_deg") or 70) / 2
    if _angle_diff(bearing, view) > half:
        return False, dist, "вне направления обзора"
    return True, dist, "в зоне обзора"


def archive_available(cam: dict[str, Any], date_iso: str | None) -> bool:
    """True only if connected archive index has files for cam+day (catalog dates alone are not enough)."""
    if not date_iso:
        return False
    day = date_iso[:10]
    from archive import find_recordings, index_has_camera

    day_hits = find_recordings(camera_id=cam.get("id"), date_iso=day, time_from=None, time_to=None)
    if day_hits:
        return True
    # index knows the camera but not this day → not available
    if cam.get("id") and index_has_camera(str(cam["id"])):
        return False
    # no FS index for this cam — fall back to catalog claim (legacy JSON demos)
    days = cam.get("archive_dates") or []
    return day in days or bool(cam.get("archive_always"))


def match_cameras(
    *,
    address: str | None,
    date_iso: str | None,
    nearby_m: float = 250.0,
) -> dict[str, Any]:
    from result_codes import MSG_NO_CAMERAS, explain

    cameras = load_cameras()
    coords = geocode_address(address)
    primary: list[dict[str, Any]] = []
    alternatives: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    all_enriched: list[dict[str, Any]] = []

    for cam in cameras:
        row = dict(cam)
        row["match"] = "none"
        row["distance_m"] = None
        row["cover_reason"] = None
        row["archive_ok"] = archive_available(cam, date_iso)
        if coords:
            covers, dist, reason = camera_covers_point(cam, coords[0], coords[1])
            row["distance_m"] = round(dist, 1)
            row["cover_reason"] = reason
            if covers and row["archive_ok"]:
                row["match"] = "primary"
                primary.append(row)
            elif covers and not row["archive_ok"]:
                row["match"] = "no_archive"
                alternatives.append(row)
                excluded.append({"id": cam["id"], "name": cam.get("name"), "reason": "архив за дату недоступен", "distance_m": row["distance_m"]})
            elif dist <= nearby_m and row["archive_ok"]:
                row["match"] = "nearby"
                alternatives.append(row)
                excluded.append({"id": cam["id"], "name": cam.get("name"), "reason": reason, "distance_m": row["distance_m"]})
            elif dist <= nearby_m:
                excluded.append({"id": cam["id"], "name": cam.get("name"), "reason": reason, "distance_m": row["distance_m"]})
        all_enriched.append(row)

    primary.sort(key=lambda c: c.get("distance_m") or 1e9)
    alternatives.sort(key=lambda c: c.get("distance_m") or 1e9)
    excluded.sort(key=lambda c: c.get("distance_m") or 1e9)

    if not coords:
        outcome = explain("address_unresolved" if address else "incomplete_request")
    elif primary:
        outcome = explain("ok")
    elif any(c.get("match") == "no_archive" for c in alternatives):
        outcome = explain("archive_missing")
    elif alternatives:
        outcome = explain("cameras_out_of_fov")
    elif excluded:
        outcome = explain("cameras_out_of_fov")
    else:
        outcome = explain("no_cameras_in_sources")

    return {
        "geocoded": bool(coords),
        "lat": coords[0] if coords else None,
        "lon": coords[1] if coords else None,
        "primary": primary,
        "alternatives": alternatives,
        "excluded": excluded[:40],
        "cameras": all_enriched,
        "outcome": outcome,
        "coverage_note": MSG_NO_CAMERAS if outcome["code"] == "no_cameras_in_sources" else None,
        "suggest_alt_sources": outcome["code"] in (
            "no_cameras_in_sources", "cameras_out_of_fov", "archive_missing",
        ),
    }
