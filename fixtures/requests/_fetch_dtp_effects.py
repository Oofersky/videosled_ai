"""Скачать Enos accident-evaluator → models/dtp_effects.pt (огонь/дым/тяжесть)."""
from __future__ import annotations

import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
HF = ROOT / "models" / "dtp_effects.hf.pt"
PT = ROOT / "models" / "dtp_effects.pt"


def main() -> None:
    p = hf_hub_download(
        "Enos-123/accident-evaluator-yolov8x",
        "weights/epoch90.pt",
        local_dir=str(ROOT / "models" / "_hf_dtp_effects"),
    )
    src = Path(p)
    for dst in (HF, PT):
        shutil.copy2(src, dst)
        print("wrote", dst, dst.stat().st_size)
    m = YOLO(str(PT))
    print("names", m.names)
    assert PT.stat().st_size > 1_000_000


if __name__ == "__main__":
    main()
