"""Replace AGPL road_crack weights with Apache vinothvikas1987/pothole-detection-yolov8."""
from __future__ import annotations

import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
HF = ROOT / "models" / "road_crack.hf.pt"
PT = ROOT / "models" / "road_crack.pt"


def main() -> None:
    p = hf_hub_download(
        "vinothvikas1987/pothole-detection-yolov8",
        "best.pt",
        local_dir=str(ROOT / "models" / "_hf_crack_apache"),
    )
    src = Path(p)
    for dst in (HF, PT):
        if dst.is_file():
            bak = dst.with_name(dst.name + ".agpl_bak")
            if not bak.exists():
                shutil.copy2(dst, bak)
                print("bak", bak)
        shutil.copy2(src, dst)
        print("wrote", dst, dst.stat().st_size)
    m = YOLO(str(PT))
    print("names", m.names)
    assert PT.stat().st_size > 1_000_000


if __name__ == "__main__":
    main()
