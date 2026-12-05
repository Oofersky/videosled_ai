"""PDF text extract + structured fields. Never invent missing facts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from catalog import address_ambiguous, geocode_address
from gigachat_client import complete, gigachat_enabled

SYSTEM = """Ты помощник оператора системы «Видеослед».
Из текста официального запроса МВД/суда/госоргана извлеки ТОЛЬКО то, что явно есть в тексте.
Если поля нет в документе — ставь null. Не додумывай адрес, дату, время, организацию.
Ответ строго JSON-объект:
{
  "organization": string|null,
  "document_number": string|null,
  "address": string|null,
  "date": "YYYY-MM-DD"|null,
  "time_from": "HH:MM"|null,
  "time_to": "HH:MM"|null,
  "place_description": string|null,
  "request_type": "period"|"event"|null,
  "event_types": string[]|null,
  "visual_cues": string[]|null
}
request_type=period — запрос записей за интервал без поиска конкретного события.
request_type=event — описано происшествие (ДТП, пожар и т.п.), нужен анализ содержания.
Только JSON."""


def extract_pdf_text_layer(path: Path) -> str:
    """Text layer via PyMuPDF (fallback pypdf)."""
    try:
        import pymupdf

        doc = pymupdf.open(str(path))
        parts = [(page.get_text("text") or "").strip() for page in doc]
        doc.close()
        return "\n".join(p for p in parts if p).strip()
    except Exception:
        pass
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        parts = []
        for page in reader.pages:
            try:
                t = page.extract_text() or ""
            except Exception:
                t = ""
            if t.strip():
                parts.append(t.strip())
        return "\n".join(parts).strip()
    except Exception:
        return ""


def ocr_pdf_pages(path: Path, *, max_pages: int = 3) -> tuple[str, bool]:
    """OCR scanned pages. Needs pytesseract + Tesseract OCR installed; else returns ('', False)."""
    try:
        import pymupdf
        import pytesseract
        from PIL import Image
    except ImportError:
        return "", False

    try:
        doc = pymupdf.open(str(path))
    except Exception:
        return "", False

    parts: list[str] = []
    try:
        for i, page in enumerate(doc):
            if i >= max_pages:
                break
            pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            try:
                txt = pytesseract.image_to_string(img, lang="rus+eng")
            except Exception:
                try:
                    txt = pytesseract.image_to_string(img, lang="eng")
                except Exception:
                    txt = ""
            if txt and txt.strip():
                parts.append(txt.strip())
    finally:
        doc.close()
    text = "\n".join(parts).strip()
    return text, bool(text)


def extract_pdf_text(path: Path) -> tuple[str, bool]:
    """Return (text, ocr_used). OCR only if text layer empty."""
    text = extract_pdf_text_layer(path)
    if text:
        return text, False
    ocr_text, ok = ocr_pdf_pages(path)
    return ocr_text, ok


def _parse_json_obj(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", text)
        if not m:
            return {}
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return {}
    return data if isinstance(data, dict) else {}


def _nullify(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, str) and not v.strip():
        return None
    if isinstance(v, str) and v.strip().lower() in {"null", "none", "н/д", "не указано"}:
        return None
    return v.strip() if isinstance(v, str) else v


_EVENT_PATTERNS: list[tuple[str, str]] = [
    (r"\bдтп\b|дорожно[- ]транспортн|столкновен|авария", "dtp"),
    (r"пожар|возгоран|горен", "fire"),
    (r"дым|задымлен", "smoke"),
    (r"драк\w*|потасов\w*|избиени\w*|нападени\w*|конфликт\w*", "fight"),
    (r"подтоплен|паводок|залитие", "flood"),
    (r"падени[ея]\s+дерев", "tree_fall"),
    (r"повреждени[ея]\s+имуществ|вандализм", "property_damage"),
    (r"трещин|выбоин|разрушен\w*\s+дорог", "road_damage"),
]


def infer_request_type(text: str, place_description: str | None) -> tuple[str | None, list[str], list[str]]:
    """period vs event from explicit wording only — no invention of facts."""
    blob = f"{text or ''}\n{place_description or ''}".lower()
    events: list[str] = []
    cues: list[str] = []
    for pat, code in _EVENT_PATTERNS:
        if re.search(pat, blob, re.I):
            events.append(code)
            cues.append(code)
    period_hint = bool(re.search(
        r"(?:предостав\w+\s+видеозапис\w*\s+за\s+период)|записи\s+за\s+период|за\s+указанн\w+\s+период|без\s+анализа\s+событ",
        blob,
        re.I,
    ))
    if events and not period_hint:
        return "event", events, cues
    if period_hint or (re.search(r"\b\d{1,2}:\d{2}\b", blob) and not events):
        return "period", events, cues
    if events:
        return "event", events, cues
    return None, events, cues


def regex_extract(text: str) -> dict[str, Any]:
    """Deterministic fallback — only captures patterns present in text."""
    out: dict[str, Any] = {
        "organization": None,
        "document_number": None,
        "address": None,
        "date": None,
        "time_from": None,
        "time_to": None,
        "place_description": None,
        "request_type": None,
        "event_types": None,
        "visual_cues": None,
    }
    if not text:
        return out

    org_m = re.search(
        r"(?:Organizatsiya|Организация)\s*:\s*([^\n]{3,120})",
        text,
        re.I,
    )
    if org_m:
        out["organization"] = org_m.group(1).strip()
    else:
        org_m = re.search(
            r"(?:от\s+)?((?:ГУ\s*)?МВД[^\n,]{0,80}|Следственн[^\n,]{0,60}|суд[^\n,]{0,60}|прокуратур[^\n,]{0,60}|GU MVD[^\n,]{0,80})",
            text,
            re.I,
        )
        if org_m:
            out["organization"] = org_m.group(1).strip()

    doc_m = re.search(
        r"(?:№|N[oо]?|исх\.?\s*№?)\s*([A-Za-zА-Яа-я0-9\-/]{3,40})",
        text,
        re.I,
    )
    if doc_m:
        out["document_number"] = doc_m.group(1).strip()

    addr_m = re.search(
        r"(?:Adres|Адрес(?:у|а)?|по\s+адресу|место)\s*[:\-]?\s*([^\n;]{5,120})",
        text,
        re.I,
    )
    if addr_m:
        out["address"] = addr_m.group(1).strip(" .;")
    else:
        street = re.search(
            r"((?:ул\.|улица|пр\.|проспект|пл\.|площадь|ul\.|pr\.)\s*[А-Яа-яЁёA-Za-z\-\s]+,?\s*\d+\s*[А-Яа-яA-Za-z]?)",
            text,
            re.I,
        )
        if street:
            out["address"] = street.group(1).strip()

    # Prefer an explicit incident date if it is present, otherwise request date.
    date_text = text
    incident = re.search(r"(?:дата\s+(?:происшествия|события|инцидента)|incident\s+date)\s*[:\-]?\s*(\d{2}\.\d{2}\.\d{4}|20\d{2}-\d{2}-\d{2})", text, re.I)
    if incident:
        date_text = incident.group(1)
    # DD.MM.YYYY or YYYY-MM-DD
    d1 = re.search(r"(?:Data|Дата)\s*:\s*(\d{2})\.(\d{2})\.(\d{4})", date_text, re.I)
    if d1:
        out["date"] = f"{d1.group(3)}-{d1.group(2)}-{d1.group(1)}"
    else:
        d1 = re.search(r"\b(\d{2})\.(\d{2})\.(\d{4})\b", date_text)
        if d1:
            out["date"] = f"{d1.group(3)}-{d1.group(2)}-{d1.group(1)}"
        else:
            d2 = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", date_text)
            if d2:
                out["date"] = d2.group(1)

    times = re.findall(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", text)
    if len(times) >= 2:
        out["time_from"] = f"{int(times[0][0]):02d}:{times[0][1]}"
        out["time_to"] = f"{int(times[1][0]):02d}:{times[1][1]}"
    elif len(times) == 1:
        out["time_from"] = f"{int(times[0][0]):02d}:{times[0][1]}"

    place = re.search(
        r"(?:Opisanie|описание|происшеств\w*|событи\w*)\s*[:\-]\s*([^\n]{5,200})",
        text,
        re.I,
    )
    if place:
        out["place_description"] = place.group(1).strip()

    rtype, events, cues = infer_request_type(text, out.get("place_description"))
    out["request_type"] = rtype
    out["event_types"] = events or None
    out["visual_cues"] = cues or None
    return out


async def ai_extract(text: str) -> tuple[dict[str, Any], bool]:
    if not text or not gigachat_enabled():
        return {}, False
    raw = await complete(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": text[:12000]},
        ],
        max_tokens=800,
    )
    if not raw:
        return {}, False
    data = _parse_json_obj(raw)
    cleaned = {k: _nullify(data.get(k)) for k in (
        "organization", "document_number", "address", "date", "time_from", "time_to",
        "place_description", "request_type",
    )}
    et = data.get("event_types")
    vc = data.get("visual_cues")
    cleaned["event_types"] = et if isinstance(et, list) else None
    cleaned["visual_cues"] = vc if isinstance(vc, list) else None
    if cleaned.get("request_type") not in ("period", "event", None):
        cleaned["request_type"] = None
    return cleaned, True


def merge_prefer_filled(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in overlay.items():
        v = _nullify(v)
        if v is not None:
            out[k] = v
        elif k not in out:
            out[k] = None
    return out


def validate_extracted(extracted: dict[str, Any]) -> dict[str, Any]:
    """Warnings / missing — AI must not fill gaps; operator sees them."""
    missing: list[str] = []
    warnings: list[str] = []
    addr = _nullify(extracted.get("address"))
    date = _nullify(extracted.get("date"))
    t_from = _nullify(extracted.get("time_from"))
    t_to = _nullify(extracted.get("time_to"))

    if not addr:
        missing.append("address")
        warnings.append("Адрес происшествия не указан в документе.")
    else:
        if address_ambiguous(addr):
            warnings.append("Адрес неоднозначен (нет номера дома или слишком общий).")
        if geocode_address(addr) is None:
            warnings.append("Адрес не сопоставлен с известными улицами города — уточните формулировку.")

    if not date:
        missing.append("date")
        warnings.append("Дата происшествия отсутствует.")
    if not t_from or not t_to:
        missing.append("time_range")
        warnings.append("Временной промежуток неполный или отсутствует.")

    needs = bool(missing) or any("неоднозначен" in w.lower() or "не сопоставлен" in w.lower() for w in warnings)
    rtype = extracted.get("request_type")
    if rtype not in ("period", "event", None):
        extracted["request_type"] = None
    if not rtype:
        # keep null — operator may set; do not invent
        pass
    from result_codes import clarification_draft, explain
    outcome = explain("incomplete_request" if needs else "ok")
    draft = clarification_draft(extracted, missing) if needs else None
    return {
        "missing": missing,
        "warnings": warnings,
        "ambiguous_address": bool(addr and address_ambiguous(addr)),
        "needs_clarification": needs,
        "outcome": outcome if needs else None,
        "clarification_draft": draft,
    }


async def analyze_pdf(path: Path) -> dict[str, Any]:
    text, ocr_used = extract_pdf_text(path)
    regex = regex_extract(text)
    ai_fields, ai_used = await ai_extract(text) if text else ({}, False)
    extracted = merge_prefer_filled(regex, ai_fields)
    extracted["raw_excerpt"] = text[:800] if text else None
    if not text:
        extracted = {
            "organization": None,
            "document_number": None,
            "address": None,
            "date": None,
            "time_from": None,
            "time_to": None,
            "place_description": None,
            "request_type": None,
            "event_types": None,
            "visual_cues": None,
            "raw_excerpt": None,
        }
    # Prefer regex request_type/events if AI left them empty
    if not extracted.get("request_type") or not extracted.get("event_types"):
        rtype, events, cues = infer_request_type(text, extracted.get("place_description"))
        extracted.setdefault("request_type", None)
        if not extracted.get("request_type"):
            extracted["request_type"] = rtype
        if not extracted.get("event_types") and events:
            extracted["event_types"] = events
        if not extracted.get("visual_cues") and cues:
            extracted["visual_cues"] = cues
    check = validate_extracted(extracted)
    if not text:
        check["warnings"] = ["Не удалось прочитать документ — заполните поля вручную."] + check["warnings"]
        check["needs_clarification"] = True
        if "address" not in check["missing"]:
            check["missing"].append("address")
    return {
        "extracted": extracted,
        "ai_used": ai_used,
        "ocr_used": ocr_used,
        "text_len": len(text),
        **check,
    }
