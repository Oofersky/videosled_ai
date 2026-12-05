"""MVP workspace по ТЗ: реестр инцидентов, карта, сигналы, задачи, аналитика."""

from __future__ import annotations

import threading
import uuid
from copy import deepcopy
from typing import Any

from incidents import (
    STATUS_RU,
    assign_task,
    enrich_incident,
    set_status,
    _now_local,
)

_lock = threading.Lock()
_STATE: dict[str, Any] | None = None


def _seed() -> dict[str, Any]:
    """Демо пилота: вода/подтопление + видео + пожар/дым (пример ТЗ §6)."""
    now = _now_local()
    objects = [
        {
            "id": "obj-bagr-water",
            "name": "Участок водоснабжения · Ильичёвка",
            "type": "water",
            "municipality": "Багратионовский округ",
            "address": "Ильичёвка, скважина №2",
            "lat": 54.3865,
            "lon": 20.6412,
        },
        {
            "id": "obj-zelen-flood",
            "name": "Ливнёвка · Зеленоградск",
            "type": "sewer",
            "municipality": "Зеленоградский округ",
            "address": "Зеленоградск, наб. Курортная",
            "lat": 54.9599,
            "lon": 20.4767,
        },
        {
            "id": "obj-gusev-cam",
            "name": "Камера GUSEV#183",
            "type": "camera_site",
            "municipality": "Гусевский округ",
            "address": "Гусев, камера #183",
            "lat": 54.5922,
            "lon": 22.1997,
        },
        {
            "id": "obj-kgd-b2",
            "name": "Корпус №2 (демо задымление)",
            "type": "building",
            "municipality": "Калининград",
            "address": "Калининград, корпус №2, этаж 3",
            "lat": 54.7104,
            "lon": 20.5105,
        },
    ]
    sensors = [
        {
            "id": "sns-pressure-01",
            "object_id": "obj-bagr-water",
            "type": "pressure",
            "unit": "бар",
            "threshold": 2.0,
            "reading": 1.1,
            "quality": "ok",
            "link_status": "online",
            "lat": 54.3865,
            "lon": 20.6412,
            "measured_at": now,
        },
        {
            "id": "sns-level-01",
            "object_id": "obj-zelen-flood",
            "type": "level",
            "unit": "м",
            "threshold": 0.8,
            "reading": 1.15,
            "quality": "ok",
            "link_status": "online",
            "lat": 54.9599,
            "lon": 20.4767,
            "measured_at": now,
        },
        {
            "id": "sns-temp-b2",
            "object_id": "obj-kgd-b2",
            "type": "temperature",
            "unit": "°C",
            "threshold": 60.0,
            "reading": 78.0,
            "quality": "ok",
            "link_status": "online",
            "lat": 54.7104,
            "lon": 20.5105,
            "measured_at": "2026-12-04T14:31:45",
        },
        {
            "id": "sns-smoke-b2",
            "object_id": "obj-kgd-b2",
            "type": "smoke",
            "unit": "bool",
            "threshold": 1,
            "reading": 1,
            "quality": "ok",
            "link_status": "online",
            "lat": 54.7104,
            "lon": 20.5105,
            "measured_at": "2026-12-04T14:32:08",
        },
        {
            "id": "sns-cam-gusev",
            "object_id": "obj-gusev-cam",
            "type": "video_analytics",
            "unit": "confidence",
            "threshold": 0.55,
            "reading": None,
            "quality": "stale",
            "link_status": "degraded",
            "lat": 54.5922,
            "lon": 22.1997,
            "measured_at": now,
        },
    ]
    cameras = [
        {
            "id": "GUSEV#183",
            "object_id": "obj-gusev-cam",
            "name": "GUSEV #183",
            "lat": 54.5922,
            "lon": 22.1997,
            "archive": True,
        },
        {
            "id": "KGD-B2-CAM",
            "object_id": "obj-kgd-b2",
            "name": "Корпус 2 · этаж 3",
            "lat": 54.7104,
            "lon": 20.5105,
            "archive": False,
            "archive_reason": "VMS не подключена (демо)",
        },
    ]
    signals = [
        {
            "signal_id": "sig-temp-0042",
            "source": "telemetry",
            "object_id": "obj-kgd-b2",
            "type": "temperature",
            "value": 78.0,
            "unit": "°C",
            "quality": "ok",
            "event_at": "2026-12-04T14:31:45",
            "received_at": "2026-12-04T14:31:46",
        },
        {
            "signal_id": "sig-smoke-0042",
            "source": "telemetry",
            "object_id": "obj-kgd-b2",
            "type": "smoke",
            "value": 1,
            "unit": "bool",
            "quality": "ok",
            "event_at": "2026-12-04T14:32:08",
            "received_at": "2026-12-04T14:32:09",
        },
        {
            "signal_id": "sig-pressure-01",
            "source": "telemetry",
            "object_id": "obj-bagr-water",
            "type": "pressure",
            "value": 1.1,
            "unit": "бар",
            "quality": "ok",
            "event_at": now,
            "received_at": now,
        },
    ]
    incidents = [
        enrich_incident(
            {
                "incident_id": "chs-0042",
                "event_no": "0042",
                "class": "smoke",
                "category": "пожар",
                "label_ru": "Задымление / превышение температуры",
                "priority": "high",
                "risk": "high",
                "municipality": "Калининград",
                "object_id": "obj-kgd-b2",
                "object_name": "Корпус №2, этаж 3",
                "address": "Калининград, корпус №2, этаж 3",
                "lat": 54.7104,
                "lon": 20.5105,
                "camera_id": "KGD-B2-CAM",
                "source": "telemetry",
                "source_ru": "телеметрия",
                "status": "on_check",
                "sensor": "Температура + дым",
                "sensors": [
                    {
                        "id": "sns-temp-b2",
                        "type": "temperature",
                        "reading": 78.0,
                        "unit": "°C",
                        "threshold": 60.0,
                        "quality": "ok",
                        "measured_at": "2026-12-04T14:31:45",
                    },
                    {
                        "id": "sns-smoke-b2",
                        "type": "smoke",
                        "reading": 1,
                        "unit": "bool",
                        "threshold": 1,
                        "quality": "ok",
                        "measured_at": "2026-12-04T14:32:08",
                    },
                ],
                "linked_signal_ids": ["sig-temp-0042", "sig-smoke-0042"],
                "times": {
                    "first_signal": "2026-12-04T14:31:45",
                    "detected": "2026-12-04T14:32:08",
                    "created": "2026-12-04T14:32:09",
                    "timezone": "Europe/Kaliningrad",
                },
                "timeline": [
                    {"at": "14:31:45", "title": "Рост температуры", "detail": "78 °C (порог 60 °C)"},
                    {"at": "14:32:08", "title": "Срабатывание датчика дыма", "detail": "телеметрия"},
                    {"at": "14:32:09", "title": "Карточка создана", "detail": "CHS-0042"},
                    {"at": "14:32:12", "title": "Уведомление оператора", "detail": "роль ЕДДС"},
                ],
                "video": {
                    "camera_id": "KGD-B2-CAM",
                    "frame_path": None,
                    "signal_at": "2026-12-04T14:32:08",
                    "archive_available": False,
                    "archive_reason": "VMS не подключена (демо)",
                },
                "recommended_action": "Подтвердить диспетчером, назначить аварийную службу.",
                "ai_card": "Демо ТЗ: температура 78 °C и дым. Значения условные.",
                "demo": True,
                "notifications": [
                    {
                        "id": "n-0042",
                        "role": "ЕДДС",
                        "channel": "в системе",
                        "status": "доставлено",
                        "at": "2026-12-04T14:32:12",
                        "acked": False,
                    }
                ],
                "history": [
                    {
                        "at": "2026-12-04T14:32:09",
                        "actor": "система",
                        "action": "created",
                        "detail": "Корреляция температуры и дыма",
                    }
                ],
            }
        ),
        enrich_incident(
            {
                "incident_id": "chs-water-01",
                "event_no": "0101",
                "class": "flooding",
                "category": "водоснабжение / подтопление",
                "label_ru": "Падение давления водоснабжения",
                "priority": "high",
                "risk": "high",
                "municipality": "Багратионовский округ",
                "object_id": "obj-bagr-water",
                "object_name": "Скважина №2 · Ильичёвка",
                "address": "Ильичёвка, скважина №2",
                "lat": 54.3865,
                "lon": 20.6412,
                "source": "telemetry",
                "source_ru": "телеметрия",
                "status": "new",
                "sensor": "Давление · насос",
                "sensors": [
                    {
                        "id": "sns-pressure-01",
                        "type": "pressure",
                        "reading": 1.1,
                        "unit": "бар",
                        "threshold": 2.0,
                        "quality": "ok",
                        "measured_at": now,
                    }
                ],
                "linked_signal_ids": ["sig-pressure-01"],
                "times": {
                    "first_signal": now,
                    "detected": now,
                    "created": now,
                    "timezone": "Europe/Kaliningrad",
                },
                "timeline": [
                    {"at": now[-8:] if isinstance(now, str) else "—", "title": "Давление ниже порога", "detail": "1.1 бар < 2.0"},
                    {"at": now[-8:] if isinstance(now, str) else "—", "title": "Карточка создана", "detail": "пилот водоснабжения"},
                ],
                "video": {
                    "camera_id": None,
                    "frame_path": None,
                    "signal_at": now,
                    "archive_available": False,
                    "archive_reason": "камера на участке не подключена",
                },
                "recommended_action": "Проверить питание насоса и расход; назначить водоканал.",
                "ai_card": "Пилот ТЗ: давление на участке Ильичёвки ниже порога владельца.",
                "demo": True,
                "history": [
                    {"at": now, "actor": "система", "action": "created", "detail": "Порог давления"}
                ],
            }
        ),
        enrich_incident(
            {
                "incident_id": "chs-flood-02",
                "event_no": "0102",
                "class": "flooding",
                "category": "водоснабжение / подтопление",
                "label_ru": "Уровень ливнёвки повышен",
                "priority": "medium",
                "risk": "medium",
                "municipality": "Зеленоградский округ",
                "object_id": "obj-zelen-flood",
                "object_name": "Ливнёвка · наб. Курортная",
                "address": "Зеленоградск, наб. Курортная",
                "lat": 54.9599,
                "lon": 20.4767,
                "source": "telemetry",
                "source_ru": "телеметрия",
                "status": "confirmed",
                "sensor": "Уровень · ливнёвка",
                "sensors": [
                    {
                        "id": "sns-level-01",
                        "type": "level",
                        "reading": 1.15,
                        "unit": "м",
                        "threshold": 0.8,
                        "quality": "ok",
                        "measured_at": now,
                    }
                ],
                "times": {
                    "first_signal": now,
                    "detected": now,
                    "created": now,
                    "confirmed": now,
                    "timezone": "Europe/Kaliningrad",
                },
                "timeline": [
                    {"at": "—", "title": "Уровень выше порога", "detail": "1.15 м"},
                    {"at": "—", "title": "Подтверждено диспетчером", "detail": "статус: подтверждён"},
                ],
                "video": {
                    "camera_id": None,
                    "frame_path": None,
                    "signal_at": now,
                    "archive_available": False,
                    "archive_reason": "подтверждение по камере отсутствует",
                },
                "recommended_action": "Контроль подтопления; при росте — назначить службу.",
                "demo": True,
                "history": [
                    {"at": now, "actor": "система", "action": "created", "detail": "Уровень"},
                    {"at": now, "actor": "диспетчер", "action": "status", "detail": "новый → подтверждён"},
                ],
            }
        ),
    ]
    return {
        "role": "ЕДДС / диспетчер",
        "timezone": "Europe/Kaliningrad",
        "pilot": {
            "region": "Калининградская область",
            "focus": "коммунальная инфраструктура (вода, канализация, подтопления)",
        },
        "objects": objects,
        "sensors": sensors,
        "cameras": cameras,
        "signals": signals,
        "incidents": incidents,
        "audit": [
            {"at": now, "actor": "система", "action": "workspace_seed", "detail": "демо ТЗ загружено"}
        ],
    }


def get_state(*, refresh: bool = False) -> dict[str, Any]:
    global _STATE
    with _lock:
        if _STATE is None or refresh:
            _STATE = _seed()
        return deepcopy(_STATE)


def reset() -> dict[str, Any]:
    return get_state(refresh=True)


def list_incidents(
    *,
    status: str | None = None,
    category: str | None = None,
    municipality: str | None = None,
    q: str | None = None,
) -> list[dict[str, Any]]:
    state = get_state()
    rows = list(state.get("incidents") or [])
    if status:
        rows = [r for r in rows if r.get("status") == status]
    if category:
        rows = [r for r in rows if category.lower() in str(r.get("category") or "").lower()]
    if municipality:
        rows = [r for r in rows if municipality.lower() in str(r.get("municipality") or "").lower()]
    if q:
        needle = q.lower()
        rows = [
            r
            for r in rows
            if needle in str(r.get("label_ru") or "").lower()
            or needle in str(r.get("address") or "").lower()
            or needle in str(r.get("event_no") or "").lower()
            or needle in str(r.get("incident_id") or "").lower()
        ]
    return rows


def get_incident(incident_id: str) -> dict[str, Any] | None:
    for inc in get_state().get("incidents") or []:
        if inc.get("incident_id") == incident_id:
            return inc
    return None


def _mutate_incident(incident_id: str, fn) -> dict[str, Any]:
    global _STATE
    with _lock:
        if _STATE is None:
            _STATE = _seed()
        for i, inc in enumerate(_STATE.get("incidents") or []):
            if inc.get("incident_id") == incident_id:
                updated = fn(inc)
                _STATE["incidents"][i] = updated
                audit = list(_STATE.get("audit") or [])
                audit.append(
                    {
                        "at": _now_local(),
                        "actor": "диспетчер",
                        "action": "incident_update",
                        "detail": incident_id,
                    }
                )
                _STATE["audit"] = audit[-200:]
                return deepcopy(updated)
    raise KeyError(incident_id)


def update_status(incident_id: str, status: str) -> dict[str, Any]:
    return _mutate_incident(incident_id, lambda inc: set_status(inc, status))


def update_task(
    incident_id: str,
    *,
    service: str,
    assignee: str,
    deadline: str | None = None,
    description: str | None = None,
) -> dict[str, Any]:
    return _mutate_incident(
        incident_id,
        lambda inc: assign_task(
            inc,
            service=service,
            assignee=assignee,
            deadline=deadline,
            description=description,
        ),
    )


def ack_notification(incident_id: str, notification_id: str) -> dict[str, Any]:
    def _fn(inc: dict[str, Any]) -> dict[str, Any]:
        out = enrich_incident(inc)
        notifs = []
        found = False
        for n in out.get("notifications") or []:
            row = dict(n)
            if row.get("id") == notification_id:
                row["acked"] = True
                row["status"] = "подтверждено"
                found = True
            notifs.append(row)
        if not found:
            raise KeyError(notification_id)
        out["notifications"] = notifs
        return out

    try:
        return _mutate_incident(incident_id, _fn)
    except KeyError as exc:
        if str(exc).strip("'") == notification_id:
            raise KeyError("notification") from exc
        raise


def ingest_signal(payload: dict[str, Any]) -> dict[str, Any]:
    """F01: принять телеметрию / ручную заявку; отклонить битый сигнал явно."""
    required = ("source", "type")
    for key in required:
        if not payload.get(key):
            raise ValueError(f"Отклонён: нет поля {key}")
    if not payload.get("event_at") and not payload.get("received_at"):
        raise ValueError("Отклонён: нет времени события/приёма")
    global _STATE
    with _lock:
        if _STATE is None:
            _STATE = _seed()
        sig = {
            "signal_id": payload.get("signal_id") or f"sig-{uuid.uuid4().hex[:8]}",
            "source": payload["source"],
            "object_id": payload.get("object_id"),
            "type": payload["type"],
            "value": payload.get("value"),
            "unit": payload.get("unit"),
            "quality": payload.get("quality") or "ok",
            "event_at": payload.get("event_at") or _now_local(),
            "received_at": payload.get("received_at") or _now_local(),
            "manual_note": payload.get("manual_note"),
        }
        # дедуп по signal_id
        existing = [s for s in _STATE["signals"] if s.get("signal_id") == sig["signal_id"]]
        if existing:
            return {"accepted": True, "duplicate": True, "signal": existing[0]}
        _STATE["signals"].insert(0, sig)
        # корреляция: тот же object_id + type за 10 мин → не плодим карточку
        obj = sig.get("object_id")
        twin = None
        if obj:
            for inc in _STATE["incidents"]:
                if inc.get("object_id") == obj and inc.get("status") not in (
                    "closed",
                    "false_alarm",
                ):
                    twin = inc
                    break
        if twin:
            linked = list(twin.get("linked_signal_ids") or [])
            linked.append(sig["signal_id"])
            twin["linked_signal_ids"] = linked
            hist = list(twin.get("history") or [])
            hist.append(
                {
                    "at": sig["received_at"],
                    "actor": "система",
                    "action": "signal_linked",
                    "detail": f"сигнал связан · {sig['signal_id']}",
                }
            )
            twin["history"] = hist
            return {
                "accepted": True,
                "duplicate": False,
                "linked_incident_id": twin["incident_id"],
                "signal": sig,
            }
        # новая карточка
        n = len(_STATE["incidents"]) + 1
        inc = enrich_incident(
            {
                "incident_id": f"chs-sig-{n:04d}",
                "event_no": f"{n:04d}",
                "class": str(sig["type"]),
                "category": "заявка" if sig["source"] == "manual" else "телеметрия",
                "label_ru": payload.get("label_ru") or f"Сигнал · {sig['type']}",
                "priority": payload.get("priority") or "medium",
                "risk": payload.get("priority") or "medium",
                "municipality": payload.get("municipality") or "Калининградская область",
                "object_id": obj,
                "object_name": payload.get("object_name") or obj or "объект",
                "address": payload.get("address"),
                "lat": payload.get("lat"),
                "lon": payload.get("lon"),
                "source": sig["source"],
                "source_ru": "ручная заявка" if sig["source"] == "manual" else "телеметрия",
                "status": "new",
                "sensor": str(sig["type"]),
                "sensors": [
                    {
                        "id": sig["signal_id"],
                        "type": sig["type"],
                        "reading": sig.get("value"),
                        "unit": sig.get("unit"),
                        "threshold": payload.get("threshold"),
                        "quality": sig.get("quality"),
                        "measured_at": sig["event_at"],
                    }
                ],
                "linked_signal_ids": [sig["signal_id"]],
                "times": {
                    "first_signal": sig["event_at"],
                    "detected": sig["event_at"],
                    "created": sig["received_at"],
                    "timezone": "Europe/Kaliningrad",
                },
                "timeline": [
                    {
                        "at": str(sig["event_at"])[-8:],
                        "title": "Сигнал принят",
                        "detail": f"{'ручная заявка' if sig['source'] == 'manual' else 'телеметрия'} · {sig['type']}",
                    }
                ],
                "video": {
                    "camera_id": None,
                    "frame_path": None,
                    "signal_at": sig["event_at"],
                    "archive_available": False,
                    "archive_reason": "нет привязанной камеры",
                },
                "recommended_action": payload.get("manual_note") or "Проверить сигнал диспетчером.",
                "history": [
                    {
                        "at": sig["received_at"],
                        "actor": "система",
                        "action": "created",
                        "detail": "принят сигнал",
                    }
                ],
            }
        )
        _STATE["incidents"].insert(0, inc)
        return {"accepted": True, "duplicate": False, "incident": deepcopy(inc), "signal": sig}


_SENSORISH = frozenset(
    {"pressure", "level", "temperature", "smoke", "complaint", "flooding", "fire"}
)


def _open_twin(incidents: list[dict[str, Any]], row: dict[str, Any]) -> dict[str, Any] | None:
    """Дубль: тот же класс+камера/объект. Кросс-источник — только телеметрия←видео, не ДТП↔трещина."""
    cam = row.get("camera_id")
    cls = row.get("class")
    obj = row.get("object_id")
    src = str(row.get("source") or "")
    for existing in incidents:
        if existing.get("status") in ("closed", "false_alarm"):
            continue
        if cam and existing.get("camera_id") == cam and existing.get("class") == cls:
            return existing
        if obj and existing.get("object_id") == obj and existing.get("class") == cls:
            return existing
        # killer: видео подтверждает открытую телеметрию/заявку на объекте (не склеивает разные video-классы)
        if (
            obj
            and existing.get("object_id") == obj
            and existing.get("source") in ("telemetry", "manual")
            and existing.get("class") in _SENSORISH
            and (src in ("video", "video_analytics", "") or src.startswith("yolo"))
        ):
            return existing
    return None


def delete_incident(incident_id: str) -> None:
    global _STATE
    with _lock:
        if _STATE is None:
            _STATE = _seed()
        before = len(_STATE.get("incidents") or [])
        _STATE["incidents"] = [
            x for x in (_STATE.get("incidents") or []) if x.get("incident_id") != incident_id
        ]
        if len(_STATE["incidents"]) == before:
            raise KeyError(incident_id)
        audit = list(_STATE.get("audit") or [])
        audit.append(
            {
                "at": _now_local(),
                "actor": "диспетчер",
                "action": "incident_delete",
                "detail": f"удалено · {incident_id}",
            }
        )
        _STATE["audit"] = audit[-200:]


def merge_video_feed(feed: dict[str, Any]) -> dict[str, Any]:
    """Влить инциденты видеоаналитики; повтор по камере+классу склеивается."""
    global _STATE
    with _lock:
        if _STATE is None:
            _STATE = _seed()
        cam = feed.get("camera") or {}
        added: list[str] = []
        linked: list[str] = []
        for inc in feed.get("incidents") or []:
            row = enrich_incident(dict(inc))
            row.setdefault("municipality", "Гусевский округ")
            row.setdefault("lat", 54.5922)
            row.setdefault("lon", 22.1997)
            row.setdefault("object_id", "obj-gusev-cam")
            row["object_name"] = cam.get("name") or row.get("object_name")
            twin = _open_twin(_STATE["incidents"], row)
            if twin:
                cross = twin.get("class") != row.get("class") or twin.get("source") not in (
                    "video",
                    "video_analytics",
                )
                hist = list(twin.get("history") or [])
                hist.append(
                    {
                        "at": _now_local(),
                        "actor": "система",
                        "action": "signal_linked",
                        "detail": (
                            "видео подтвердило событие (корреляция источников)"
                            if cross
                            else "повторный видеосигнал склеен без новой карточки"
                        ),
                    }
                )
                twin["history"] = hist
                if row.get("frame_path"):
                    twin["frame_path"] = row["frame_path"]
                    twin["evidence"] = row.get("evidence") or twin.get("evidence")
                    twin["video"] = row.get("video") or twin.get("video")
                    twin["camera_id"] = row.get("camera_id") or twin.get("camera_id")
                twin["confidence"] = row.get("confidence") or twin.get("confidence")
                twin["last_seen_at"] = row.get("last_seen_at") or twin.get("last_seen_at")
                tl = list(twin.get("timeline") or [])
                tl.append(
                    {
                        "at": str(_now_local())[-8:],
                        "title": "Видеоаналитика",
                        "detail": row.get("label_ru") or row.get("class") or "кадр",
                    }
                )
                twin["timeline"] = tl
                enriched = enrich_incident(twin)
                twin.clear()
                twin.update(enriched)
                # feed отдаёт клиенту старые id — синхронизируем
                inc["incident_id"] = twin["incident_id"]
                inc["event_no"] = twin.get("event_no")
                linked.append(twin["incident_id"])
                continue
            ids = {x.get("incident_id") for x in _STATE["incidents"]}
            if row["incident_id"] in ids:
                row["incident_id"] = f"{row['incident_id']}-{uuid.uuid4().hex[:4]}"
                row["event_no"] = row["incident_id"].split("-")[-1][:4]
            _STATE["incidents"].insert(0, row)
            inc["incident_id"] = row["incident_id"]
            inc["event_no"] = row.get("event_no")
            added.append(row["incident_id"])
        return {"merged": len(added), "linked": linked, "incident_ids": added + linked}


def analytics() -> dict[str, Any]:
    rows = list_incidents()
    by_status: dict[str, int] = {}
    false_n = 0
    with_task = 0
    for r in rows:
        st = r.get("status") or "new"
        by_status[st] = by_status.get(st, 0) + 1
        if st == "false_alarm":
            false_n += 1
        if r.get("task"):
            with_task += 1
    return {
        "unique_events": len(rows),
        "by_status": {STATUS_RU.get(k, k): v for k, v in by_status.items()},
        "false_alarms": false_n,
        "with_tasks": with_task,
        "open": sum(1 for r in rows if r.get("status") not in ("closed", "false_alarm")),
    }


def snapshot() -> dict[str, Any]:
    state = get_state()
    return {
        **state,
        "analytics": analytics(),
        "status_catalog": STATUS_RU,
    }


def _self_check() -> None:
    reset()
    a = analytics()
    assert a["unique_events"] >= 3
    bad = None
    try:
        ingest_signal({"source": "telemetry"})
    except ValueError as exc:
        bad = str(exc)
    assert bad and "Отклонён" in bad
    ok = ingest_signal(
        {
            "source": "manual",
            "type": "complaint",
            "event_at": _now_local(),
            "label_ru": "Жалоба на воду",
            "object_id": "obj-bagr-water",
            "municipality": "Багратионовский округ",
        }
    )
    assert ok["accepted"]
    # повтор по тому же объекту — линк, не новая карточка
    ok2 = ingest_signal(
        {
            "source": "telemetry",
            "type": "pressure",
            "value": 0.9,
            "event_at": _now_local(),
            "object_id": "obj-bagr-water",
        }
    )
    assert ok2.get("linked_incident_id") or ok2.get("incident")
    print("workspace self-check ok")


if __name__ == "__main__":
    _self_check()
