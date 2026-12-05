"""Create demo request PDFs (Latin text so Helvetica extracts cleanly)."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "fixtures" / "requests"


def _write_pdf(path: Path, lines: list[str]) -> None:
    y_cmds = ["BT", "/F1 11 Tf", "72 720 Td"]
    first = True
    for line in lines:
        safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if first:
            y_cmds.append(f"({safe}) Tj")
            first = False
        else:
            y_cmds.append("0 -18 Td")
            y_cmds.append(f"({safe}) Tj")
    y_cmds.append("ET")
    stream = "\n".join(y_cmds).encode("latin-1")

    writer = PdfWriter()
    page = writer.add_blank_page(width=595, height=842)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    contents = DecodedStreamObject()
    contents.set_data(stream)
    contents_ref = writer._add_object(contents)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
    )
    page[NameObject("/Contents")] = contents_ref
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        writer.write(f)


def main() -> None:
    full = OUT / "sample_mvd_lenina.pdf"
    _write_pdf(
        full,
        [
            "Zapros GU MVD",
            "Organizatsiya: GU MVD Rossii po Kaliningradskoy oblasti",
            "Adres: Leninskiy prospekt, 30",
            "Data: 12.03.2026",
            "Vremya: 14:30 - 15:15",
            "Opisanie: DTP u peshehodnogo perehoda u doma 8",
        ],
    )
    (OUT / "sample_mvd_lenina.txt").write_text(
        "Официальный запрос\n"
        "Организация: ГУ МВД России по Калининградской области\n"
        "Адрес: Ленинский проспект, 30\n"
        "Дата: 12.03.2026\n"
        "Время: 14:30 - 15:15\n"
        "Описание происшествия: ДТП на пешеходном переходе у дома 8\n",
        encoding="utf-8",
    )
    incomplete = OUT / "sample_incomplete_mira.pdf"
    _write_pdf(
        incomplete,
        [
            "Zapros suda",
            "Organizatsiya: Kaliningradskiy gorodskoy sud",
            "Adres: pr. Mira",
            "Data: 12.03.2026",
        ],
    )
    print(full, "->", repr(PdfReader(str(full)).pages[0].extract_text()[:120]))
    print(incomplete, "ok")


if __name__ == "__main__":
    main()
