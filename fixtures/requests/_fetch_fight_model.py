"""Скачать YOLO fight → models/fight.pt (+ короткое демо-видео при наличии)."""
from __future__ import annotations

import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
HF = ROOT / "models" / "fight.hf.pt"
PT = ROOT / "models" / "fight.pt"
VID = ROOT / "fixtures" / "videos" / "fight_pobedy.mp4"


def main() -> None:
    # AyushYele/Sentinel_Ai — класс `fight` (MIT-friendly demo weights)
    repo = "AyushYele/Sentinel_Ai"
    files = list_repo_files(repo)
    weight = next((f for f in files if f.endswith(".pt") and "best" in f.lower()), None)
    if weight is None:
        weight = next((f for f in files if f.endswith(".pt")), None)
    if not weight:
        raise SystemExit(f"no .pt in {repo}: {files[:20]}")
    p = hf_hub_download(repo, weight, local_dir=str(ROOT / "models" / "_hf_fight"))
    src = Path(p)
    for dst in (HF, PT):
        shutil.copy2(src, dst)
        print("wrote", dst, dst.stat().st_size)
    m = YOLO(str(PT))
    print("names", m.names)
    assert "fight" in {str(v).lower() for v in m.names.values()} or any(
        "fight" in str(v).lower() or "violence" in str(v).lower() for v in m.names.values()
    )
    assert PT.stat().st_size > 1_000_000
    if not VID.is_file():
        print("note: put demo mp4 at", VID)


if __name__ == "__main__":
    main()
