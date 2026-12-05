"""Официальный шаблон проекта ответа (редактируемый DOCX)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _fmt_size(num_bytes: int | None) -> str:
    if not num_bytes or num_bytes <= 0:
        return "указать по факту выгрузки"
    gib = num_bytes / (1024**3)
    if gib >= 1:
        return f"{gib:.1f}".replace(".", ",") + " Гб"
    mib = num_bytes / (1024**2)
    if mib >= 1:
        return f"{mib:.0f} Мб"
    return f"{num_bytes} байт"


def build_response_docx(
    request_row: dict[str, Any],
    videos: list[dict[str, Any]],
    *,
    export_dir: Path,
    package_bytes: int | None = None,
    catalog_number: str | None = None,
    phone_agreed: bool = True,
) -> dict[str, str]:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("Для черновика DOCX требуется установить python-docx") from exc

    extracted = request_row.get("extracted") or {}
    rid = str(request_row.get("id") or "—")
    catalog = (catalog_number or f"ВС-{rid}").strip()
    address = (
        extracted.get("address")
        or extracted.get("place_description")
        or "указать проверенный участок"
    )
    size_label = _fmt_size(package_bytes)
    org = request_row.get("organization") or extracted.get("organization") or ""

    document = Document()
    document.add_heading("Проект официального ответа", level=0)
    document.add_paragraph(
        "Черновик по шаблону ГКУ КО «Безопасный город». "
        "Подпись, визирование, регистрация и выдача — вне сервиса. "
        "Удалите абзацы, которые не соответствуют фактическому результату проверки."
    )
    if org:
        document.add_paragraph(f"По обращению: {org}")
    if extracted.get("document_number") or extracted.get("document_date"):
        document.add_paragraph(
            f"Входящий номер / дата: {extracted.get('document_number') or '—'} / "
            f"{extracted.get('document_date') or '—'}"
        )

    agree = (
        ", согласованные с Вами посредством телефонной связи,"
        if phone_agreed
        else ""
    )
    document.add_paragraph(
        "Государственное казенное учреждение Калининградской области «Безопасный город» сообщает, "
        f"что Ваш запрос рассмотрен. Все имеющиеся видеоданные{agree} были выгружены из архива "
        f"АПК «Безопасный город» и сохранены под каталожным номером «{catalog}»."
    )
    document.add_paragraph(
        "Получить видеоматериалы можете по адресу нашего Учреждения, предоставив носитель "
        f"цифровой информации ({size_label}). Срок хранения каталога 90 суток."
    )
    document.add_paragraph(
        f"В городе Калининграде по адресу {address} камеры АПК «Безопасный город» не установлены."
    )
    document.add_paragraph(
        "Дополнительно информируем, что срок хранения записей в видеоархиве АПК "
        "«Безопасный город» не превышает тридцати суток, в связи с чем предоставить "
        "видеоматериалы за более ранний период не представляется возможным."
    )

    document.add_heading("Приложения к пакету", level=1)
    if videos:
        for video in videos:
            document.add_paragraph(
                f"{video.get('camera_id') or 'Камера'} — "
                f"{video.get('date') or extracted.get('date') or 'дата не указана'}, "
                f"{video.get('clip_from') or video.get('time_from') or '—'}–"
                f"{video.get('clip_to') or video.get('time_to') or '—'}; "
                f"ID: {video.get('id') or '—'}",
                style="List Bullet",
            )
    else:
        document.add_paragraph(
            "Указать фактически сформированные приложения.",
            style="List Bullet",
        )

    document.add_paragraph("")
    document.add_paragraph("______________________________")
    document.add_paragraph("Подписант / виза")

    target = export_dir / "proekt_otveta.docx"
    document.save(target)
    return {
        "url": "/uploads/exports/" + target.parent.name + "/" + target.name,
        "file": target.name,
        "catalog_number": catalog,
        "package_size_label": size_label,
    }
