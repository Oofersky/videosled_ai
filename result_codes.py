"""Structured negative / partial outcomes — never collapse everything to «видео не найдено»."""

from __future__ import annotations

from typing import Any

# Expert-facing wording (§11, §14)
MSG_NO_CAMERAS = (
    "В подключённых источниках видеонаблюдения камеры, обеспечивающие "
    "необходимый обзор указанной территории, не обнаружены."
)

CODES: dict[str, str] = {
    "ok": "Записи найдены в подключённом архиве.",
    "incomplete_request": "В обращении недостаточно сведений для поиска.",
    "address_unresolved": "Адрес не удалось определить.",
    "no_cameras_in_sources": MSG_NO_CAMERAS,
    "cameras_out_of_fov": "Камеры поблизости есть, но не охватывают необходимую территорию (вне зоны/направления обзора).",
    "bearing_unknown": "Исторический ракурс поворотной камеры неизвестен — нельзя утверждать обзор.",
    "camera_offline": "Камера числится в реестре, но за указанный период в подключённых источниках нет подтверждения работоспособности/записей.",
    "archive_missing": "За запрошенную дату в подключённом видеоархиве записей этой камеры нет.",
    "archive_retention": (
        "За запрошенную дату записей нет. Возможные причины: истёк срок хранения, "
        "день не попал в выгрузку хранилища или архив за эту дату не подключён к системе."
    ),
    "archive_not_in_index": (
        "Камера подходит по зоне обзора, но в подключённом индексе архива нет файлов этой камеры "
        "(хранилище не подключено / не проиндексировано для камеры)."
    ),
    "archive_partial": "За дату записи есть, но запрошенный временной интервал ими не покрыт (пропуск или другой слот).",
    "file_corrupt": "Видеофайл повреждён или недоступен.",
    "event_not_found": (
        "Запрошенный период обработан, но соответствующее событие не обнаружено. "
        "Отсутствие детекции не доказывает отсутствие происшествия."
    ),
    "event_unsupported": "Анализ видео не поддерживает указанные признаки — требуется ручная проверка оператором.",
    "period_ready": "Запрошенный период извлечён без анализа содержания (тип запроса — предоставление записей).",
    "technical_error": "Произошла техническая ошибка при обработке.",
}

NEXT_ACTIONS: dict[str, str] = {
    "incomplete_request": "Подготовьте запрос на уточнение адреса/даты/времени у отправителя.",
    "address_unresolved": "Уточните адрес (улица, дом, ориентир) и повторите поиск камер.",
    "no_cameras_in_sources": "Рассмотрите дополнительные разрешённые источники (магазины, УК) для официального запроса или оформите отказ.",
    "cameras_out_of_fov": "Проверьте альтернативные камеры рядом или расширьте зону поиска; не выдавайте «неподходящий» ракурс за подтверждённый.",
    "bearing_unknown": "Не включайте камеру в подтверждённые без данных о ракурсе на момент события.",
    "camera_offline": "Уточните у владельца архива, работала ли камера в этот период.",
    "archive_missing": "Укажите другую дату или запросите архив у владельца камеры вне этой системы.",
    "archive_retention": "Сверьте срок хранения у владельца архива; при необходимости запросите выгрузку за дату отдельно.",
    "archive_not_in_index": "Подключите/проиндексируйте хранилище этой камеры (Обработка → Переиндексировать) или запросите файлы у владельца.",
    "archive_partial": "Расширьте поиск на ±5–15 мин или выдайте соседние слоты и отметьте пропуск интервала в ответе.",
    "file_corrupt": "Повторите индексацию; при повторе — исключите файл из выдачи.",
    "event_not_found": "Передайте весь официальный период на ручной просмотр оператору.",
    "event_unsupported": "Выдайте интервал оператору для ручной проверки.",
    "period_ready": "Проверьте фрагменты и сохраните пакет материалов локально.",
    "technical_error": "Повторите этап; при повторе — сохраните лог.",
}


def explain(code: str | None, *, detail: str | None = None) -> dict[str, Any]:
    """message = short operator line; detail = situational fact (shown once, not in yellow warns)."""
    key = code or "technical_error"
    return {
        "code": key,
        "message": CODES.get(key, CODES["technical_error"]),
        "next_action": NEXT_ACTIONS.get(key, NEXT_ACTIONS["technical_error"]),
        "detail": (detail or "").strip() or None,
    }


def clarification_draft(extracted: dict[str, Any], missing: list[str]) -> str:
    """Project letter — operator edits before sending; never auto-sent."""
    org = extracted.get("organization") or "адресат"
    addr = extracted.get("address") or "—"
    date = extracted.get("date") or "—"
    gaps = ", ".join(missing) if missing else "ключевые реквизиты"
    return (
        f"Уважаемые коллеги ({org}),\n\n"
        f"По обращению (адрес: {addr}, дата: {date}) для поиска видеозаписей "
        f"недостаточно сведений: {gaps}.\n"
        f"Просим уточнить недостающие данные для продолжения обработки.\n\n"
        f"С уважением,\nоператор системы «Видеослед»"
    )


_ARCHIVE_WARN_RX = (
    r"архив|запис(ей|и) нет|срок хранения|индекс|подключённ|хранилище|"
    r"видеоархив|не покрыт|слоты:|даты в индексе|archive_"
)


def is_archive_warning(text: str) -> bool:
    import re
    return bool(re.search(_ARCHIVE_WARN_RX, text or "", re.I))


def dedupe_warnings(warnings: list[str], outcome: dict[str, Any] | None = None) -> list[str]:
    """Drop duplicates and anything already covered by outcome (esp. archive diagnoses)."""
    skip: set[str] = set()
    if outcome:
        for k in ("message", "next_action", "detail"):
            v = (outcome.get(k) or "").strip()
            if v:
                skip.add(v)
    out: list[str] = []
    seen: set[str] = set()
    for w in warnings:
        s = (w or "").strip()
        if not s or s in seen or s in skip:
            continue
        if outcome and outcome.get("message") and (
            s == outcome["message"] or outcome["message"] in s or s in outcome["message"]
        ):
            continue
        if outcome and outcome.get("detail") and outcome["detail"] in s:
            continue
        if outcome and outcome.get("code") and is_archive_warning(s):
            # outcome already explains archive situation — no yellow twin
            continue
        seen.add(s)
        out.append(s)
    return out
