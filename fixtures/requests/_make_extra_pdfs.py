"""PDF: ДТП (пр. Мира) + трещины (Багратиона) + отказ (Правая набережная)."""
from pathlib import Path
import re
import sys

import pymupdf

from pdf_analyze import extract_pdf_text, regex_extract

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT))
FONT = next((str(p) for p in (Path(r"C:\Windows\Fonts\arial.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")) if p.exists()), None)
FONTB = next((str(p) for p in (Path(r"C:\Windows\Fonts\arialbd.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")) if p.exists()), FONT)

DOCS = [
    {
        "out": "test_zapros_mira_20_dtp.pdf",
        "txt": "test_zapros_mira_20_dtp.txt",
        "body": """ОФИЦИАЛЬНЫЙ ЗАПРОС
о предоставлении видеозаписи с камер наружного наблюдения

Организация: ГУ МВД России по Калининградской области
Адрес: Калининград, пр. Мира, 20
Дата: 12.03.2026
Время: 10:00 - 11:00
Описание: ДТП на пешеходном переходе у дома 20, стол столкновения транспортных средств, требуется кадр/запись с камер.

Исх. № 7/2026-ВА
Контакт: оперативный дежурный, тел. (4012) 00-00-00
""",
        "checks": {"address": "Мира", "date": "2026-03-12", "time_from": "10:00"},
    },
    {
        "out": "test_zapros_bagration_crack.pdf",
        "txt": "test_zapros_bagration_crack.txt",
        "body": """ОФИЦИАЛЬНЫЙ ЗАПРОС
о предоставлении материалов фотовидеофиксации

Организация: ГУ МВД России по Калининградской области
Адрес: Калининград, ул. Багратиона, 3
Дата: 12.03.2026
Время: 14:00 - 16:00
Описание: Разрушение покрытия проезжей части, продольные и сетчатые трещины асфальта, требуется фиксация состояния дороги с камер.

Исх. № 8/2026-ВА
Контакт: оперативный дежурный, тел. (4012) 00-00-00
""",
        "checks": {"address": "Багратиона", "date": "2026-03-12", "time_from": "14:00"},
    },
    {
        "out": "test_zapros_pobedy_fight.pdf",
        "txt": "test_zapros_pobedy_fight.txt",
        "body": """ОФИЦИАЛЬНЫЙ ЗАПРОС
о предоставлении видеозаписи с камер наружного наблюдения

Организация: ГУ МВД России по Калининградской области
Адрес: Калининград, пр. Победы, 1
Дата: 04.12.2026
Время: 18:00 - 19:00
Описание: событие — драка (потасовка) между несколькими людьми у остановки общественного транспорта. Проверить указанный интервал и сохранить исходный видеоматериал.

Исх. № 12/2026-ВА
Контакт: оперативный дежурный, тел. (4012) 00-00-00
""",
        "checks": {"address": "Победы", "date": "2026-12-04", "time_from": "18:00"},
        "event": "fight",
    },
    {
        "out": "test_zapros_pravaya_nab_no_cam.pdf",
        "txt": "test_zapros_pravaya_nab_no_cam.txt",
        "body": """ОФИЦИАЛЬНЫЙ ЗАПРОС
о предоставлении видеозаписи с камер наружного наблюдения

Организация: ГУ МВД России по Калининградской области
Адрес: Калининград, ул. Правая набережная, пересечение с ул. Вагоностроительной
Дата: 20.11.2026
Время: 09:00 - 11:00
Описание: ДТП / дорожный инцидент. Требуются имеющиеся видеозаписи АПК «Безопасный город» за указанный период по данному участку. При отсутствии камер или записей — официальный ответ о невозможности предоставления материалов.

Исх. № 19/2026-ВА
Контакт: оперативный дежурный, тел. (4012) 00-00-00
""",
        "checks": {"address": "Правая набережная", "date": "2026-11-20", "time_from": "09:00"},
        "event": "dtp",
    },
]


def _write(path: Path, body: str) -> None:
    if not FONT:
        raise RuntimeError("No supported TrueType font found")
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_font(fontname="f1", fontfile=FONT)
    page.insert_font(fontname="fb", fontfile=FONTB)
    y = 72
    for i, line in enumerate(body.strip().splitlines()):
        page.insert_text(
            (72, y), line,
            fontname="fb" if i == 0 else "f1",
            fontsize=14 if i == 0 else 11,
            color=(0.1, 0.1, 0.12),
        )
        y += 22 if line.strip() else 12
    doc.save(str(path))
    doc.close()


def main() -> None:
    for d in DOCS:
        out = ROOT / d["out"]
        (ROOT / d["txt"]).write_text(d["body"].strip() + "\n", encoding="utf-8")
        _write(out, d["body"])
        text, ocr = extract_pdf_text(out)
        ex = regex_extract(text)
        assert not ocr and text, (ocr, text)
        addr = re.sub(r"\s+", " ", (ex.get("address") or "").replace("\xa0", " "))
        assert d["checks"]["address"] in addr, ex
        assert ex.get("date") == d["checks"]["date"], ex
        assert ex.get("time_from") == d["checks"]["time_from"], ex
        if "event" in d:
            assert ex.get("request_type") == "event", ex
            assert d["event"] in (ex.get("event_types") or []), ex
        print(f"OK {out.name} · {ex}")


if __name__ == "__main__":
    main()
