"""Build fixtures/demo_archive tree from existing short MP4s (TEST DATA ONLY)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from archive_index import add_source, reindex  # noqa: E402

SRC = ROOT / "fixtures" / "videos"
OUT = ROOT / "fixtures" / "demo_archive"

# camera_id → list of (date, HH-MM-SS stem, source filename)
# Intentional gaps are useful for archive coverage diagnostics.
# Short synthetic source videos are placed into one-hour demo archive slots;
# this is a file-backed demo representation, not continuous CCTV footage.
LAYOUT: list[tuple[str, str, str, str]] = [
    # gap between slots is intentional so archive coverage diagnostics are testable
    ("KGD-LEN-30", "2026-12-04", "12-00-00", "lenina8_1430.mp4"),
    ("KGD-LEN-30", "2026-12-04", "14-00-00", "dtp_video_2.mp4"),  # демо-ДТП (локальное)
    ("KGD-LEN-30", "2026-12-04", "15-00-00", "lenina8_1500.mp4"),  # отдельная следующая запись
    ("KGD-LEN-30", "2026-12-03", "14-00-00", "lenina8_1430.mp4"),
    ("KGD-LEN-15", "2026-12-04", "14-00-00", "lenina10_1430.mp4"),  # nearby, wrong bearing
    ("KGD-MIR-20", "2026-12-04", "10-00-00", "mira_1000.mp4"),
    ("KGD-MIR-20", "2026-12-04", "13-00-00", "mira_1000.mp4"),
    ("KGD-BAG-03", "2026-12-04", "14-00-00", "bagration_1400.mp4"),
    ("KGD-CHR-05", "2026-12-04", "12-00-00", "fire_chern.mp4"),
    ("KGD-POB-01", "2026-12-04", "18-00-00", "fight_pobedy.mp4"),
]


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    readme = OUT / "README.txt"
    readme.write_text(
        "ТЕСТОВЫЙ видеоархив «Видеослед». Не является реальными записями Безопасного города.\n"
        "Структура: camera_id / YYYY-MM-DD / HH-MM-SS.mp4\n"
        "Встроенные записи — синтетические MP4 длительностью несколько секунд.\n"
        "Временные слоты для демонстрации: по 1 часу (ролики синтетические и длятся несколько секунд).\n"
        "Тестовые камеры: KGD-LEN-30, KGD-LEN-15, KGD-MIR-20, KGD-BAG-03, KGD-CHR-05, KGD-POB-01.\n"
        "Сборка пропускает камеры, для которых нет исходного видеофайла.\n",
        encoding="utf-8",
    )
    for cam, day, stem, src_name in LAYOUT:
        src = SRC / src_name
        if not src.exists():
            print("skip missing", src)
            continue
        dest_dir = OUT / cam / day
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{stem}{src.suffix}"
        shutil.copy2(src, dest)
        print("wrote", dest.relative_to(ROOT))

    # The tree reuses short synthetic source clips. The archive metadata only
    # searchable slots are layout metadata, distinct from the short synthetic media duration.

    add_source(
        source_id="demo_fs",
        name="Демо-архив (тестовый)",
        root="fixtures/demo_archive",
        layout="camera_date_file",
        default_segment_minutes=60,
        demo=True,
    )
    # Also register a second layout example (flat) pointing at same tree is enough once
    idx = reindex(source_ids=["demo_fs"])
    print("indexed", idx.get("count"), "files; gaps", len(idx.get("gaps") or []))


if __name__ == "__main__":
    main()
