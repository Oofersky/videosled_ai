"""Grow open_manhole set from existing _raw CCTV: more synthetic holes + variants.

shortcut: synthetic labels; upgrade when real annotated manholes exist.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2

import build_manhole_dataset as bmd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datasets" / "open_manhole"
RAW = OUT / "_raw"
TEST = ROOT / "data_test_photos"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--positives", type=int, default=180)
    ap.add_argument("--negatives", type=int, default=40)
    ap.add_argument("--variants", type=int, default=2, help="synthetic holes per source frame")
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--test-n", type=int, default=8)
    args = ap.parse_args()

    frames = sorted(RAW.glob("*.jpeg")) + sorted(RAW.glob("*.jpg"))
    if len(frames) < 20:
        raise SystemExit(f"need _raw frames under {RAW}, have {len(frames)}")

    rng = random.Random(args.seed)
    pick = frames[:]
    rng.shuffle(pick)

    pos_dir = OUT / "_positives"
    if pos_dir.exists():
        shutil.rmtree(pos_dir)
    pos_dir.mkdir(parents=True)

    labeled: list[tuple[Path, str]] = []
    i = 0
    for src in pick:
        if len(labeled) >= args.positives:
            break
        for v in range(args.variants):
            if len(labeled) >= args.positives:
                break
            img = cv2.imread(str(src))
            if img is None:
                continue
            x1, y1, x2, y2 = bmd.draw_open_manhole(img, random.Random(args.seed + i * 17 + v))
            h, w = img.shape[:2]
            dest = pos_dir / f"pos_{i:04d}_v{v}_{src.stem}.jpg"
            cv2.imwrite(str(dest), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            labeled.append((dest, bmd.to_yolo(x1, y1, x2, y2, w, h)))
            i += 1

    rng.shuffle(pick)
    negatives: list[tuple[Path, None]] = []
    for p in pick:
        if len(negatives) >= args.negatives:
            break
        negatives.append((p, None))

    all_items = labeled + negatives
    rng.shuffle(all_items)
    n_val = max(16, int(len(all_items) * 0.2))
    for split in ("train", "val"):
        d = OUT / split
        if d.exists():
            shutil.rmtree(d)
    bmd.write_split(all_items[n_val:], OUT / "train")
    bmd.write_split(all_items[:n_val], OUT / "val")

    (OUT / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {OUT.as_posix()}",
                "train: train/images",
                "val: val/images",
                "names:",
                "  0: open_manhole",
                "",
            ]
        ),
        encoding="utf-8",
    )

    # clean + manhole test samples (positives for demo of boxes after train)
    TEST.mkdir(parents=True, exist_ok=True)
    for old in TEST.glob("test_manhole_*.jpg"):
        old.unlink()
    for old in TEST.glob("test_open_manhole_*.jpg"):
        old.unlink()
    mh = labeled[:]
    rng.shuffle(mh)
    for n, (src, _) in enumerate(mh[: args.test_n], start=1):
        (TEST / f"test_open_manhole_{n:02d}.jpg").write_bytes(src.read_bytes())

    print(
        {
            "positives": len(labeled),
            "negatives": len(negatives),
            "train": len(all_items) - n_val,
            "val": n_val,
            "test_open_manhole": args.test_n,
        }
    )


if __name__ == "__main__":
    main()
