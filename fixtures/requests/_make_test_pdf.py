"""One-shot: build demo MVD request PDF (Cyrillic) for upload testing."""
from pathlib import Path

import pymupdf

from pdf_analyze import extract_pdf_text, regex_extract

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "test_zapros_leninskiy_30.pdf"
TXT = ROOT / "test_zapros_leninskiy_30.txt"

BODY = """ОФИЦИАЛЬНЫЙ ЗАПРОС
о предоставлении видеозаписи с камер наружного наблюдения

Организация: ГУ МВД России по Калининградской области
Адрес: Калининград, Ленинский проспект, 30
Дата: 12.03.2026
Время: 14:30 - 15:15
Описание: ДТП на пешеходном переходе у дома 30, требуется запись с камер, ориентированных на проезжую часть и тротуар.

Исх. № 3/2026-ВА
Контакт: оперативный дежурный, тел. (4012) 00-00-00
"""


def main() -> None:
    TXT.write_text(BODY.strip() + "\n", encoding="utf-8")
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_font(fontname="f1", fontfile="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    page.insert_font(fontname="fb", fontfile="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    y = 72
    for i, line in enumerate(BODY.strip().splitlines()):
        fn = "fb" if i == 0 else "f1"
        size = 14 if i == 0 else 11
        page.insert_text((72, y), line, fontname=fn, fontsize=size, color=(0.1, 0.1, 0.12))
        y += 22 if line.strip() else 12
    doc.save(str(OUT))
    doc.close()

    text, ocr = extract_pdf_text(OUT)
    ex = regex_extract(text)
    assert not ocr and text, (ocr, text)
    assert ex.get("organization") and "МВД" in ex["organization"], ex
    assert ex.get("address") and "Ленинский" in ex["address"], ex
    assert ex.get("date") == "2026-03-12", ex
    assert ex.get("time_from") == "14:30" and ex.get("time_to") == "15:15", ex
    print(f"OK {OUT} ({OUT.stat().st_size} bytes)")
    print(ex)


if __name__ == "__main__":
    main()
