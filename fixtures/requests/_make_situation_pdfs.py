"""PDF + фото только под реальные веса: яма (road_crack.pt), огонь/дым (dtp_effects.pt).
ДТП и трещины уже закрыты отдельными zapros."""
from __future__ import annotations

from pathlib import Path

import pymupdf

from pdf_analyze import extract_pdf_text, regex_extract

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
PHOTOS = PROJECT / "fixtures" / "photos"
ASSETS = Path(r"C:\Users\artem\.cursor\projects\c-Users-artem-Documents-hackathon26\assets")


def _font_pair() -> tuple[str, str]:
    candidates = [
        (Path(r"C:\Windows\Fonts\arial.ttf"), Path(r"C:\Windows\Fonts\arialbd.ttf")),
        (Path(r"C:\Windows\Fonts\segoeui.ttf"), Path(r"C:\Windows\Fonts\segoeuib.ttf")),
        (
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ),
    ]
    for regular, bold in candidates:
        if regular.exists():
            return str(regular), str(bold if bold.exists() else regular)
    raise SystemExit("No TTF font found")


FONT, FONTB = _font_pair()

# только то, что дают dtp.pt / road_crack.pt / dtp_effects.pt
DOCS = [
    {
        "out": "test_zapros_pobedy_pothole.pdf",
        "event": "road_damage",
        "photo": "pothole_pobedy_01.jpg",
        "asset": "pothole_cam_kgd.jpg",
        "camera_id": "KGD-POB-01",
        "camera_name": "пр. Победы, 1",
        "body": """ОФИЦИАЛЬНЫЙ ЗАПРОС
о предоставлении материалов фотовидеофиксации

Организация: ГУ МВД России по Калининградской области
Адрес: Калининград, пр. Победы, 1
Дата: 14.03.2026
Время: 09:00 - 11:00
Описание: Яма / выбойна на проезжей части у дома 1, требуется фиксация повреждения дорожного покрытия с камер.

Исх. № 9/2026-ВА
Контакт: оперативный дежурный, тел. (4012) 00-00-00
""",
        "checks": {"address": "Победы", "date": "2026-03-14", "time_from": "09:00"},
        "label": "Яма · фото 09:20",
    },
    {
        "out": "test_zapros_chern_fire.pdf",
        "event": "fire",
        "photo": "fire_chern_01.jpg",
        "asset": "fire_cam_kgd.jpg",
        "camera_id": "KGD-CHR-05",
        "camera_name": "ул. Черняховского, 5",
        "body": """ОФИЦИАЛЬНЫЙ ЗАПРОС
о предоставлении видеозаписи с камер наружного наблюдения

Организация: ГУ МВД России по Калининградской области
Адрес: Калининград, ул. Черняховского, 5
Дата: 14.03.2026
Время: 21:00 - 22:00
Описание: Возгорание у проезжей части, требуется запись с камер с признаками огня.

Исх. № 10/2026-ВА
Контакт: оперативный дежурный, тел. (4012) 00-00-00
""",
        "checks": {"address": "Черняховского", "date": "2026-03-14", "time_from": "21:00"},
        "label": "Пожар · фото 21:12",
    },
    {
        "out": "test_zapros_sovetsky_smoke.pdf",
        "event": "smoke",
        "photo": "smoke_sov_01.jpg",
        "asset": "smoke_cam_kgd.jpg",
        "camera_id": "KGD-SOV-22",
        "camera_name": "Советский пр., 22",
        "body": """ОФИЦИАЛЬНЫЙ ЗАПРОС
о предоставлении видеозаписи с камер наружного наблюдения

Организация: ГУ МВД России по Калининградской области
Адрес: Калининград, Советский проспект, 22
Дата: 14.03.2026
Время: 18:00 - 19:30
Описание: Густой дым в зоне обзора камеры, требуется фиксация задымления.

Исх. № 11/2026-ВА
Контакт: оперативный дежурный, тел. (4012) 00-00-00
""",
        "checks": {"address": "Советский", "date": "2026-03-14", "time_from": "18:00"},
        "label": "Дым · фото 18:40",
    },
]

KEEP_EVENTS = {"dtp", "road_crack", "road_damage", "fire", "smoke"}


def _write_pdf(path: Path, body: str) -> None:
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


def _copy_photo(asset_name: str, dest_name: str) -> Path:
    src = ASSETS / asset_name
    if not src.exists():
        raise FileNotFoundError(src)
    PHOTOS.mkdir(parents=True, exist_ok=True)
    dest = PHOTOS / dest_name
    dest.write_bytes(src.read_bytes())
    return dest


def _purge_stale() -> None:
    stale_pdfs = [
        "test_zapros_zhelezn_manhole.pdf",
        "test_zapros_donskoe_obstructed.pdf",
        "test_zapros_klin_flood.pdf",
        "test_zapros_aprelya_bin.pdf",
        "test_zapros_pobedy_fight.pdf",
        "test_zapros_moskovsky_abandoned.pdf",
    ]
    stale_photos = [
        "manhole_zhe_01.jpg",
        "obstructed_don_01.jpg",
        "flood_klin_01.jpg",
        "overflow_apr_01.jpg",
        "fight_pov_01.jpg",
        "abandoned_mos_01.jpg",
    ]
    for name in stale_pdfs:
        for p in (ROOT / name, ROOT / name.replace(".pdf", ".txt")):
            if p.exists():
                p.unlink()
    for name in stale_photos:
        p = PHOTOS / name
        if p.exists():
            p.unlink()


def main() -> None:
    import json

    _purge_stale()

    archive_path = PROJECT / "data" / "archive.json"
    archive = json.loads(archive_path.read_text(encoding="utf-8"))
    archive["recordings"] = [
        r for r in archive.get("recordings", [])
        if not str(r.get("id", "")).startswith("rec-sit-")
        or r.get("event") in KEEP_EVENTS
    ]
    # drop leftover non-model sit entries
    archive["recordings"] = [
        r for r in archive["recordings"]
        if not (
            str(r.get("id", "")).startswith("rec-sit-")
            and r.get("event") not in KEEP_EVENTS
        )
    ]

    existing_ids = {r.get("id") for r in archive["recordings"]}

    for d in DOCS:
        out = ROOT / d["out"]
        (ROOT / d["out"].replace(".pdf", ".txt")).write_text(d["body"].strip() + "\n", encoding="utf-8")
        _write_pdf(out, d["body"])
        text, ocr = extract_pdf_text(out)
        ex = regex_extract(text)
        assert not ocr and text, (ocr, text)
        assert d["checks"]["address"] in (ex.get("address") or ""), ex
        assert ex.get("date") == d["checks"]["date"], ex
        assert ex.get("time_from") == d["checks"]["time_from"], ex
        photo = _copy_photo(d["asset"], d["photo"])
        print(f"OK {out.name} · {photo.name}")

        entry = {
            "id": f"rec-sit-{d['event']}",
            "camera_id": d["camera_id"],
            "camera_name": d["camera_name"],
            "date": d["checks"]["date"],
            "time_from": d["checks"]["time_from"],
            "time_to": "23:59",
            "duration_sec": 1,
            "media_url": f"/fixtures/photos/{d['photo']}",
            "media_type": "photo",
            "event": d["event"],
            "label": d["label"],
        }
        # replace any old sit id for this event
        archive["recordings"] = [
            r for r in archive["recordings"]
            if not (str(r.get("id", "")).startswith("rec-sit-") and r.get("event") == d["event"])
        ]
        archive["recordings"].append(entry)
        existing_ids.add(entry["id"])

    archive_path.write_text(json.dumps(archive, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"archive sit events: {[r['event'] for r in archive['recordings'] if str(r.get('id','')).startswith('rec-sit-')]}")


if __name__ == "__main__":
    main()
