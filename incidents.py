"""ZoneGate + evidence chain → карточка ЧС для диспетчера.

Камера = датчик. Цель — полная картина события (что/где/когда/хронология),
а не рассылка в внешние службы.
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

LABEL_RU = {
    "open_manhole": "Открытый люк",
    "dtp": "ДТП",
    "road_crack": "Трещина асфальта",
    "camera_obstructed": "Камера закрыта / нет обзора",
    "flooding": "Затопление",
    "overflow_bin": "Переполненный контейнер",
    "road_damage": "Повреждение дороги",
    "fire": "Пожар / огонь",
    "smoke": "Дым",
    "fight": "Потасовка",
    "assault": "Нападение",
    "suspicious_object": "Подозрительный предмет",
    "abandoned_object": "Брошенный предмет",
}

ZONE_RU = {
    "roadway": "проезжая часть",
    "sidewalk": "тротуар",
    "unknown": "неизвестно",
    "no_zone_config": "зона не задана",
    "outside_risk_zone": "вне зоны риска",
    "passed": "пропущено",
}

SOURCE_RU = {
    "fixture": "разметка",
    "yolo": "нейросеть",
    "yolo_world": "нейросеть",
    "dataset": "прогон датасета",
    "camera": "камера",
}

EVIDENCE_RU = {
    "repeated_frames": "несколько кадров",
    "single_frame": "один кадр",
}


def zone_label(zone: str | None) -> str:
    if not zone:
        return "неизвестно"
    if zone in ZONE_RU:
        return ZONE_RU[zone]
    if zone.startswith("in_zone:"):
        return zone_label(zone.split(":", 1)[1])
    return zone

RISK = {
    "open_manhole": "high",
    "dtp": "high",
    "road_crack": "medium",
    "camera_obstructed": "high",
    "flooding": "high",
    "overflow_bin": "medium",
    "road_damage": "medium",
    "fire": "high",
    "smoke": "high",
    "fight": "high",
    "assault": "high",
    "suspicious_object": "high",
    "abandoned_object": "high",
}

SENSOR = {
    "open_manhole": "Видеодатчик · открытый люк",
    "dtp": "Видеодатчик · ДТП",
    "road_crack": "Видеодатчик · трещина асфальта",
    "camera_obstructed": "Видеодатчик · нет обзора",
    "flooding": "Видеодатчик · затопление",
    "overflow_bin": "Видеодатчик · ТКО",
    "road_damage": "Видеодатчик · дорога",
    "fire": "Видеодатчик · огонь",
    "smoke": "Видеодатчик · дым",
    "fight": "Видеодатчик · потасовка",
    "assault": "Видеодатчик · нападение",
    "suspicious_object": "Видеодатчик · подозрительный предмет",
    "abandoned_object": "Видеодатчик · брошенный предмет",
}

ACTION = {
    "open_manhole": "Проверить зону на карте/кадре, оценить доступ людей/транспорта, взять в работу.",
    "dtp": "Зафиксировать сцену по кадрам, оценить масштаб, отметить статус.",
    "road_crack": "Оценить трещину покрытия по кадрам, отметить статус.",
    "camera_obstructed": "Проверить канал камеры — закрыт объектив или сбой сигнала.",
    "flooding": "Оценить зону затопления по кадрам и хронологии.",
    "overflow_bin": "Зафиксировать переполнение, поставить статус.",
    "road_damage": "Оценить повреждение покрытия по доказательствам.",
    "fire": "Критично: сверить кадры, поднять приоритет, взять в работу.",
    "smoke": "Проверить дым по цепочке кадров, исключить ложное.",
    "fight": "Оценить сцену, зафиксировать хронологию.",
    "assault": "Оценить сцену, зафиксировать хронологию.",
    "suspicious_object": "Проверить объект на кадрах, исключить ложное.",
    "abandoned_object": "Проверить объект на кадрах, исключить ложное.",
}

# ТЗ §6: новый → … → закрыт / ложное. Старые ключи — алиасы API.
STATUSES = (
    "new",
    "on_check",
    "confirmed",
    "assigned",
    "in_work",
    "restored",
    "closed",
    "false_alarm",
)
STATUS_ALIASES = {
    "in_review": "on_check",
    "auto_routed": "assigned",
    "resolved": "closed",
    "false_positive": "false_alarm",
    "suppressed": "false_alarm",
}
STATUS_RU = {
    "new": "новый",
    "on_check": "на проверке",
    "confirmed": "подтверждён",
    "assigned": "назначен",
    "in_work": "в работе",
    "restored": "восстановлен",
    "closed": "закрыт",
    "false_alarm": "ложное срабатывание",
}
TASK_STATUSES = ("open", "in_progress", "done", "cancelled")


def _bbox_center(bbox: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2, (y1 + y2) / 2


def point_in_rect(x: float, y: float, rect: list[float]) -> bool:
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def zone_gate(detection: dict[str, Any], camera: dict[str, Any]) -> tuple[bool, str]:
    """Return (allowed, reason). Outside risk ROI → drop from auto feed."""
    bbox = detection.get("bbox")
    zones = camera.get("risk_zones") or []
    if not bbox or len(bbox) != 4 or not zones:
        return True, "no_zone_config"
    cx, cy = _bbox_center([float(v) for v in bbox])
    for zone in zones:
        rect = zone.get("bbox")
        if rect and len(rect) == 4 and point_in_rect(cx, cy, [float(v) for v in rect]):
            return True, f"in_zone:{zone.get('name') or zone.get('type') or 'risk'}"
    return False, "outside_risk_zone"


def apply_zone_gate(
    detections: list[dict[str, Any]], camera: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kept, dropped = [], []
    for det in detections:
        ok, reason = zone_gate(det, camera)
        item = dict(det)
        item["zone_gate"] = reason
        if ok:
            # inherit zone type from matching ROI when possible
            if reason.startswith("in_zone:"):
                item["zone"] = item.get("zone") or reason.split(":", 1)[1]
            kept.append(item)
        else:
            dropped.append(item)
    return kept, dropped


def _stamp(det: dict[str, Any]) -> str:
    raw = det.get("timestamp")
    if raw:
        return str(raw)[:19]
    t = det.get("time_seconds")
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        if t >= 1000:
            return f"кадр · {int(t // 1000) + 1}"
        return f"t+{float(t):.1f}с"
    return "—"


def build_timeline(
    cluster: list[dict[str, Any]], *, label: str, camera_id: str
) -> list[dict[str, str]]:
    """Хронология ЧС: первый признак → подтверждение → создание карточки."""
    first, last = cluster[0], cluster[-1]
    best = max(cluster, key=lambda d: float(d.get("confidence") or 0))
    conf = best.get("confidence")
    conf_s = f"{float(conf):.0%}" if conf is not None else "—"
    events = [
        {
            "at": _stamp(first),
            "title": "Первый признак",
            "detail": f"{camera_id}: {label}",
        },
        {
            "at": _stamp(best),
            "title": "Подтверждение датчиком",
            "detail": f"Видеоаналитика · уверенность {conf_s}",
        },
    ]
    if last is not first and _stamp(last) != _stamp(first):
        events.append(
            {
                "at": _stamp(last),
                "title": "Последний кадр цепочки",
                "detail": f"Кадров в событии: {len(cluster)}",
            }
        )
    events.append(
        {
            "at": _stamp(best),
            "title": "Карточка ЧС создана",
            "detail": "Событие в очереди диспетчера",
        }
    )
    return events


def group_incidents(
    detections: list[dict[str, Any]],
    *,
    camera: dict[str, Any],
    max_gap_seconds: float = 180.0,
    min_iou: float = 0.15,
    class_filter: str | None = "open_manhole",
) -> list[dict[str, Any]]:
    """Merge nearby same-class detections on one camera into ЧС-карточки."""
    rows = []
    for det in detections:
        cls = det.get("class")
        if class_filter and cls != class_filter:
            continue
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        t = float(det.get("time_seconds") or 0)
        rows.append({**det, "time_seconds": t, "bbox": [float(v) for v in bbox]})
    rows.sort(key=lambda d: d["time_seconds"])

    clusters: list[list[dict[str, Any]]] = []
    for det in rows:
        placed = False
        for cluster in clusters:
            last = cluster[-1]
            if det["class"] != last["class"]:
                continue
            # разные фото прогона — разные сцены (не склеивать в одно ЧС)
            sid, lid = det.get("scene_id"), last.get("scene_id")
            if sid is not None or lid is not None:
                if sid != lid:
                    continue
            if det["time_seconds"] - last["time_seconds"] > max_gap_seconds:
                continue
            if iou(det["bbox"], last["bbox"]) < min_iou:
                continue
            cluster.append(det)
            placed = True
            break
        if not placed:
            clusters.append([det])

    incidents = []
    for i, cluster in enumerate(clusters, start=1):
        best = max(cluster, key=lambda d: float(d.get("confidence") or 0))
        first, last = cluster[0], cluster[-1]
        cls = best["class"]
        zone = best.get("zone") or "unknown"
        evidence = [
            {
                "role": "first",
                "frame_path": first.get("frame_path"),
                "time_seconds": first["time_seconds"],
                "confidence": first.get("confidence"),
                "bbox": first.get("bbox"),
            },
            {
                "role": "best",
                "frame_path": best.get("frame_path"),
                "time_seconds": best["time_seconds"],
                "confidence": best.get("confidence"),
                "bbox": best.get("bbox"),
            },
            {
                "role": "last",
                "frame_path": last.get("frame_path"),
                "time_seconds": last["time_seconds"],
                "confidence": last.get("confidence"),
                "bbox": last.get("bbox"),
            },
        ]
        # dedupe identical paths while keeping roles
        seen_paths = set()
        evidence_unique = []
        for ev in evidence:
            key = (ev["frame_path"], ev["time_seconds"], ev["role"])
            if key in seen_paths:
                continue
            seen_paths.add(key)
            evidence_unique.append(ev)

        label = LABEL_RU.get(cls, cls)
        cam_id = str(camera.get("camera_id") or "CAM")
        first_at = first.get("timestamp") or first["time_seconds"]
        created_at = best.get("timestamp") or best["time_seconds"]
        incidents.append(
            enrich_incident(
                {
                    "incident_id": f"chs-{i:04d}",
                    "event_no": f"{i:04d}",
                    "class": cls,
                    "category": _category_for(cls),
                    "label_ru": label,
                    "confidence": best.get("confidence"),
                    "bbox": best.get("bbox"),
                    "camera_id": camera.get("camera_id"),
                    "address": camera.get("address"),
                    "municipality": camera.get("municipality") or "Калининградская область",
                    "object_name": camera.get("name") or camera.get("address") or cam_id,
                    "lat": camera.get("lat"),
                    "lon": camera.get("lon"),
                    "zone": zone,
                    "zone_ru": zone_label(zone),
                    "influence_zone": zone_label(zone),
                    "priority": RISK.get(cls, "medium"),
                    "risk": RISK.get(cls, "medium"),
                    "sensor": SENSOR.get(cls, "Видеодатчик"),
                    "sensors": [
                        {
                            "id": f"vid-{cam_id}",
                            "type": "video_analytics",
                            "reading": float(best.get("confidence") or 0),
                            "unit": "confidence",
                            "threshold": 0.55,
                            "quality": "ok",
                            "measured_at": created_at,
                        }
                    ],
                    "recommended_action": ACTION.get(cls, "Проверить на месте."),
                    "timeline": build_timeline(cluster, label=label, camera_id=cam_id),
                    "times": {
                        "first_signal": first_at,
                        "detected": first_at,
                        "created": created_at,
                        "timezone": "Europe/Kaliningrad",
                    },
                    "first_seen_at": first_at,
                    "last_seen_at": last.get("timestamp") or last["time_seconds"],
                    "frame_path": best.get("frame_path"),
                    "video": {
                        "camera_id": cam_id,
                        "frame_path": best.get("frame_path"),
                        "signal_at": created_at,
                        "archive_available": bool(best.get("frame_path")),
                        "archive_reason": None if best.get("frame_path") else "архив недоступен",
                    },
                    "evidence": evidence_unique,
                    "evidence_kind": "repeated_frames" if len(cluster) > 1 else "single_frame",
                    "evidence_kind_ru": (
                        EVIDENCE_RU["repeated_frames"]
                        if len(cluster) > 1
                        else EVIDENCE_RU["single_frame"]
                    ),
                    "detection_count": len(cluster),
                    "source": best.get("source") or "fixture",
                    "source_ru": SOURCE_RU.get(
                        best.get("source") or "fixture", best.get("source") or "разметка"
                    ),
                    "status": "new",
                    "task": None,
                    "response": {
                        "service": None,
                        "assignee": None,
                        "deadline": None,
                        "actions": [],
                        "comments": [],
                    },
                    "history": [
                        {
                            "at": created_at,
                            "actor": "system",
                            "action": "created",
                            "detail": "Карточка создана по сигналу видеоаналитики",
                        }
                    ],
                    "notifications": [],
                    "zone_gate": best.get("zone_gate") or "passed",
                    "killer_feature": "хронология + цепочка доказательств",
                    "ai_card": (
                        f"Анализ: {label} в зоне «{zone_label(zone)}» "
                        f"({camera.get('address') or cam_id}). "
                        f"{ACTION.get(cls, '')}"
                    ),
                }
            )
        )
    return incidents


def _category_for(cls: str) -> str:
    if cls in ("flooding",):
        return "водоснабжение / подтопление"
    if cls in ("fire", "smoke"):
        return "пожар"
    if cls in ("open_manhole", "road_damage", "road_crack", "overflow_bin"):
        return "благоустройство / ЖКХ"
    if cls == "dtp":
        return "ДТП"
    return "прочее"


def enrich_incident(inc: dict[str, Any]) -> dict[str, Any]:
    """Дозаполняет поля карточки ТЗ §6 без потери уже заданных значений."""
    out = dict(inc)
    cls = str(out.get("class") or "")
    out.setdefault("category", _category_for(cls))
    out.setdefault("municipality", "Калининградская область")
    out.setdefault("object_name", out.get("address") or out.get("camera_id") or "объект")
    out.setdefault("priority", out.get("risk") or "medium")
    out.setdefault("risk", out.get("priority") or "medium")
    out.setdefault("influence_zone", out.get("zone_ru") or zone_label(out.get("zone")))
    out.setdefault("timezone", "Europe/Kaliningrad")
    times = dict(out.get("times") or {})
    times.setdefault("first_signal", out.get("first_seen_at"))
    times.setdefault("detected", out.get("first_seen_at"))
    times.setdefault("created", out.get("first_seen_at"))
    times.setdefault("timezone", "Europe/Kaliningrad")
    out["times"] = times
    out.setdefault(
        "video",
        {
            "camera_id": out.get("camera_id"),
            "frame_path": out.get("frame_path"),
            "signal_at": times.get("created"),
            "archive_available": bool(out.get("frame_path")),
            "archive_reason": None if out.get("frame_path") else "архив недоступен",
        },
    )
    out.setdefault("sensors", [])
    out.setdefault(
        "response",
        {"service": None, "assignee": None, "deadline": None, "actions": [], "comments": []},
    )
    out.setdefault("history", [])
    out.setdefault("notifications", [])
    out.setdefault("task", None)
    out.setdefault("linked_signal_ids", [])
    status = STATUS_ALIASES.get(str(out.get("status") or "new"), out.get("status") or "new")
    if status not in STATUSES:
        status = "new"
    out["status"] = status
    out["status_ru"] = STATUS_RU.get(status, status)
    # Killer: корреляция источников (телеметрия / заявка / видео) — не только камеры
    srcs: list[str] = []
    src = str(out.get("source") or "")
    if src in ("telemetry", "manual", "video", "video_analytics"):
        label = {
            "telemetry": "телеметрия",
            "manual": "заявка",
            "video": "видео",
            "video_analytics": "видео",
        }.get(src, src)
        if label not in srcs:
            srcs.append(label)
    if out.get("sensors"):
        if "телеметрия" not in srcs:
            srcs.append("телеметрия")
    video = out.get("video") or {}
    if out.get("frame_path") or video.get("frame_path") or video.get("archive_available"):
        if "видео" not in srcs:
            srcs.append("видео")
    if out.get("linked_signal_ids") and "телеметрия" not in srcs and "заявка" not in srcs:
        srcs.append("сигнал")
    out["correlation"] = {
        "sources": srcs,
        "count": len(srcs),
        "multi": len(srcs) >= 2,
        "label_ru": (
            f"подтверждено {len(srcs)} источниками · " + ", ".join(srcs)
            if len(srcs) >= 2
            else (srcs[0] if srcs else "один источник")
        ),
    }
    return out


def build_incident_feed(
    payload: dict[str, Any], *, class_filter: str | None = "open_manhole"
) -> dict[str, Any]:
    camera = payload.get("camera") or {}
    detections = deepcopy(payload.get("detections") or [])
    for det in detections:
        det.setdefault("source", payload.get("source") or "fixture")

    kept, dropped = apply_zone_gate(detections, camera)
    incidents = group_incidents(kept, camera=camera, class_filter=class_filter)
    return {
        "camera": camera,
        "source": payload.get("source") or "fixture",
        "class_focus": class_filter,
        "killer_feature": {
            "id": "SourceCorrelation+Chronika",
            "title": "Корреляция источников + хроника ЧС",
            "summary": (
                "Сигналы с датчиков, заявок и видео склеиваются в одну карточку; "
                "мульти-источник снижает ложные, хроника показывает развитие во времени."
            ),
        },
        "stats": {
            "detections_in": len(detections),
            "zone_kept": len(kept),
            "zone_dropped": len(dropped),
            "incidents": len(incidents),
        },
        "zone_dropped": dropped,
        "incidents": incidents,
    }


def normalize_status(status: str) -> str:
    key = STATUS_ALIASES.get(status, status)
    if key not in STATUSES:
        raise ValueError(f"Неизвестный статус: {status}")
    return key


ACTOR_RU = {
    "dispatcher": "диспетчер",
    "system": "система",
    "admin": "администратор",
}


def actor_ru(actor: str | None) -> str:
    key = str(actor or "система")
    return ACTOR_RU.get(key, key)


def set_status(incident: dict[str, Any], status: str, *, actor: str = "диспетчер") -> dict[str, Any]:
    key = normalize_status(status)
    out = enrich_incident(incident)
    prev = out.get("status")
    out["status"] = key
    out["status_ru"] = STATUS_RU[key]
    times = dict(out.get("times") or {})
    stamp = _now_local()
    if key == "confirmed":
        times["confirmed"] = stamp
    elif key == "assigned":
        times["assigned"] = stamp
    elif key == "restored":
        times["restored"] = stamp
    elif key == "closed":
        times["closed"] = stamp
    out["times"] = times
    history = list(out.get("history") or [])
    history.append(
        {
            "at": stamp,
            "actor": actor_ru(actor),
            "action": "status",
            "detail": f"{STATUS_RU.get(prev, prev)} → {STATUS_RU[key]}",
        }
    )
    out["history"] = history
    return out


def assign_task(
    incident: dict[str, Any],
    *,
    service: str,
    assignee: str,
    deadline: str | None = None,
    description: str | None = None,
    actor: str = "диспетчер",
) -> dict[str, Any]:
    out = set_status(incident, "assigned", actor=actor)
    stamp = _now_local()
    task = {
        "task_id": f"task-{out.get('incident_id', 'x')}",
        "status": "open",
        "status_ru": "открыта",
        "service": service,
        "assignee": assignee,
        "deadline": deadline,
        "description": description or out.get("recommended_action") or "Выехать на объект",
        "created_at": stamp,
    }
    out["task"] = task
    response = dict(out.get("response") or {})
    response["service"] = service
    response["assignee"] = assignee
    response["deadline"] = deadline
    actions = list(response.get("actions") or [])
    actions.append({"at": stamp, "text": f"Назначено: {service} / {assignee}"})
    response["actions"] = actions
    out["response"] = response
    notifs = list(out.get("notifications") or [])
    notifs.append(
        {
            "id": f"n-{stamp}",
            "role": service,
            "channel": "в системе",
            "status": "доставлено",
            "at": stamp,
            "acked": False,
        }
    )
    out["notifications"] = notifs
    history = list(out.get("history") or [])
    history.append(
        {
            "at": stamp,
            "actor": actor_ru(actor),
            "action": "task_assigned",
            "detail": f"задача: {service} → {assignee}",
        }
    )
    out["history"] = history
    return out


def _now_local() -> str:
    from datetime import datetime, timezone, timedelta

    # Europe/Kaliningrad = UTC+2 (без dst-зависимостей для демо)
    return (datetime.now(timezone.utc) + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S")


def _self_check() -> None:
    camera = {
        "camera_id": "CAM-TEST",
        "address": "тест",
        "risk_zones": [{"name": "roadway", "type": "roadway", "bbox": [0, 500, 2000, 1400]}],
    }
    detections = [
        {
            "class": "open_manhole",
            "confidence": 0.8,
            "bbox": [100, 600, 200, 700],
            "time_seconds": 1,
            "frame_path": "a.jpg",
        },
        {
            "class": "open_manhole",
            "confidence": 0.9,
            "bbox": [110, 610, 210, 710],
            "time_seconds": 3,
            "frame_path": "b.jpg",
        },
        {
            "class": "open_manhole",
            "confidence": 0.7,
            "bbox": [50, 50, 100, 100],
            "time_seconds": 2,
            "frame_path": "out.jpg",
        },
    ]
    feed = build_incident_feed({"camera": camera, "detections": detections, "source": "fixture"})
    assert feed["stats"]["zone_dropped"] == 1, feed["stats"]
    assert feed["stats"]["incidents"] == 1, feed["incidents"]
    assert feed["incidents"][0]["detection_count"] == 2
    assert feed["incidents"][0]["evidence_kind"] == "repeated_frames"
    assert math.isclose(float(feed["incidents"][0]["confidence"]), 0.9)
    print("incidents self-check ok")


if __name__ == "__main__":
    _self_check()
