"""GigaChat text cards for vision detections. Vision/rules stay source of detections."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

from detect_video import CLASSES
from gigachat_client import complete, gigachat_enabled

logger = logging.getLogger(__name__)

URGENCY = {
    "open_manhole": "high",
    "flooding": "high",
    "overflow_bin": "medium",
    "road_damage": "medium",
}

SYSTEM = """Ты помощник диспетчера системы мониторинга ЧС. На вход — детекции с камеры-датчика (класс, уверенность, время, адрес).
Для каждой детекции: что произошло, срочность, что проверить диспетчеру. Без рассылки во внешние службы.
Не выдумывай объекты, которых нет во входе. Без юридических выводов. 1–2 предложения.
Ответ строго JSON-массив:
[{"index":0,"urgency":"high|medium|low","ai_card":"1-2 предложения","assignee":"контур контроля"}]
Только JSON."""


def _fallback_card(detection: dict[str, Any], *, address: str | None) -> dict[str, Any]:
    cls = detection.get("class")
    label = detection.get("label_ru") or CLASSES.get(cls, cls)
    where = address or "указанной точке"
    urgency = URGENCY.get(cls, "medium")
    assignee = "диспетчер · контроль ЧС"
    conf = detection.get("confidence")
    card = f"Анализ: {label} в районе {where}. Проверить кадры и хронологию."
    if conf is not None:
        card = (
            f"Анализ: {label} (уверенность {conf}) в районе {where}. "
            f"Проверить кадры и хронологию."
        )
    return {"urgency": urgency, "ai_card": card, "assignee": assignee, "ai_used": False}


def _parse_json_array(raw: str) -> list[Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\[[\s\S]*\]", text)
        if not m:
            return []
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return []
    return data if isinstance(data, list) else []


async def attach_cards(
    report: dict[str, Any], *, timeout_sec: float = 35.0, use_ai: bool = True
) -> dict[str, Any]:
    out = dict(report)
    detections = list(report.get("detections") or [])
    address = report.get("address")
    if not detections:
        out["ai_used"] = False
        out["alerts"] = []
        return out

    fallbacks = [_fallback_card(d, address=address) for d in detections]
    if not use_ai or not gigachat_enabled():
        alerts = []
        for d, fb in zip(detections, fallbacks):
            alerts.append({**d, **fb})
        out["ai_used"] = False
        out["alerts"] = alerts
        return out

    payload = json.dumps(
        {
            "camera_id": report.get("camera_id"),
            "address": address,
            "detections": [
                {
                    "index": i,
                    "class": d.get("class"),
                    "label_ru": d.get("label_ru"),
                    "confidence": d.get("confidence"),
                    "time_seconds": d.get("time_seconds"),
                }
                for i, d in enumerate(detections)
            ],
        },
        ensure_ascii=False,
    )

    async def _call() -> str | None:
        return await complete(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": payload},
            ],
            max_tokens=1000,
        )

    raw = None
    try:
        raw = await asyncio.wait_for(_call(), timeout=timeout_sec)
    except asyncio.TimeoutError:
        logger.warning("GigaChat cards timed out")
    except Exception as exc:
        logger.warning("GigaChat cards failed: %s", exc)

    by_index: dict[int, dict[str, Any]] = {}
    if raw:
        for item in _parse_json_array(raw):
            if not isinstance(item, dict):
                continue
            try:
                idx = int(item.get("index"))
            except (TypeError, ValueError):
                continue
            card = str(item.get("ai_card") or "").strip()[:500]
            if not card:
                continue
            urgency = str(item.get("urgency") or "medium")
            if urgency not in {"high", "medium", "low"}:
                urgency = "medium"
            by_index[idx] = {
                "urgency": urgency,
                "ai_card": card,
                "assignee": str(item.get("assignee") or "").strip()[:120] or fallbacks[idx]["assignee"],
                "ai_used": True,
            }

    alerts = []
    ai_any = False
    for i, d in enumerate(detections):
        meta = by_index.get(i) or fallbacks[i]
        ai_any = ai_any or bool(meta.get("ai_used"))
        alerts.append({**d, **meta})
    out["ai_used"] = ai_any
    out["alerts"] = alerts
    return out
