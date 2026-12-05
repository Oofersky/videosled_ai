"""Build per-class YOLO datasets from existing CCTV raw frames + synthetic overlays.

shortcut: synthetic marks on real cameras; upgrade when real labels exist.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "datasets" / "open_manhole" / "_raw"
TEST_DIR = ROOT / "data_test_photos"

# Class id is always 0 inside each single-class dataset folder.
CLASSES = (
    "fire",
    "smoke",
    "fight",
    "suspicious_object",
    "abandoned_object",
    "flooding",
    "overflow_bin",
    "road_damage",
)


def to_yolo(x1, y1, x2, y2, w, h) -> str:
    cx = ((x1 + x2) / 2) / w
    cy = ((y1 + y2) / 2) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _clip_box(x1, y1, x2, y2, w, h):
    return max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)


def draw_fire(img, rng):
    h, w = img.shape[:2]
    cx = int(rng.uniform(0.2, 0.8) * w)
    cy = int(rng.uniform(0.45, 0.85) * h)
    rw, rh = int(rng.uniform(0.06, 0.12) * w), int(rng.uniform(0.1, 0.22) * h)
    overlay = img.copy()
    for i in range(5):
        color = (20, 80 + i * 25, 255 - i * 20)  # BGR warm
        ox = cx + int(rng.uniform(-rw * 0.3, rw * 0.3))
        oy = cy - int(i * rh * 0.15)
        cv2.ellipse(overlay, (ox, oy), (rw - i * 4, rh - i * 6), 0, 0, 360, color, -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
    return _clip_box(cx - rw, cy - rh, cx + rw, cy + rh // 3, w, h)


def draw_smoke(img, rng):
    h, w = img.shape[:2]
    cx = int(rng.uniform(0.25, 0.75) * w)
    cy = int(rng.uniform(0.25, 0.6) * h)
    rw, rh = int(rng.uniform(0.1, 0.2) * w), int(rng.uniform(0.12, 0.25) * h)
    overlay = img.copy()
    for i in range(4):
        gray = int(rng.uniform(90, 160))
        ox = cx + int(rng.uniform(-rw * 0.4, rw * 0.4))
        oy = cy - int(i * rh * 0.2)
        cv2.ellipse(overlay, (ox, oy), (rw + i * 8, rh + i * 6), 0, 0, 360, (gray, gray, gray), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    return _clip_box(cx - rw - 20, cy - rh - 30, cx + rw + 20, cy + rh // 2, w, h)


def draw_fight(img, rng):
    h, w = img.shape[:2]
    cx = int(rng.uniform(0.3, 0.7) * w)
    cy = int(rng.uniform(0.5, 0.85) * h)
    pw, ph = int(0.04 * w), int(0.12 * h)
    overlay = img.copy()
    for dx in (-pw, pw):
        color = (int(rng.uniform(20, 60)),) * 3
        x1, y1 = cx + dx - pw // 2, cy - ph
        x2, y2 = cx + dx + pw // 2, cy
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.circle(overlay, ((x1 + x2) // 2, y1 - ph // 6), max(4, pw // 3), color, -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
    return _clip_box(cx - 2 * pw, cy - ph - pw, cx + 2 * pw, cy + 4, w, h)


def draw_suspicious(img, rng):
    h, w = img.shape[:2]
    bw = int(rng.uniform(0.05, 0.1) * w)
    bh = int(bw * rng.uniform(0.7, 1.3))
    x1 = int(rng.uniform(0.2, 0.7) * w)
    y1 = int(rng.uniform(0.55, 0.8) * h)
    x2, y2 = x1 + bw, y1 + bh
    color = (30, 40, 90) if rng.random() < 0.5 else (40, 40, 40)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (20, 20, 20), 2)
    return _clip_box(x1 - 2, y1 - 2, x2 + 2, y2 + 2, w, h)


def draw_flooding(img, rng):
    h, w = img.shape[:2]
    cx = int(rng.uniform(0.25, 0.75) * w)
    cy = int(rng.uniform(0.6, 0.9) * h)
    rx, ry = int(rng.uniform(0.12, 0.28) * w), int(rng.uniform(0.04, 0.1) * h)
    overlay = img.copy()
    cv2.ellipse(overlay, (cx, cy), (rx, ry), 0, 0, 360, (180, 120, 40), -1)
    cv2.ellipse(overlay, (cx, cy), (int(rx * 0.7), int(ry * 0.7)), 0, 0, 360, (220, 180, 80), -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
    return _clip_box(cx - rx, cy - ry, cx + rx, cy + ry, w, h)


def draw_bin(img, rng):
    h, w = img.shape[:2]
    bw, bh = int(rng.uniform(0.07, 0.12) * w), int(rng.uniform(0.1, 0.18) * h)
    x1 = int(rng.uniform(0.15, 0.75) * w)
    y1 = int(rng.uniform(0.45, 0.7) * h)
    x2, y2 = x1 + bw, y1 + bh
    cv2.rectangle(img, (x1, y1), (x2, y2), (50, 90, 50), -1)
    cv2.rectangle(img, (x1, y1 - bh // 5), (x2, y1), (40, 70, 40), -1)
    # overflow heap
    cv2.ellipse(img, ((x1 + x2) // 2, y1 - bh // 6), (bw // 2, bh // 5), 0, 0, 360, (60, 60, 80), -1)
    return _clip_box(x1 - 2, y1 - bh // 3, x2 + 2, y2 + 2, w, h)


def draw_road_damage(img, rng):
    h, w = img.shape[:2]
    cx = int(rng.uniform(0.25, 0.75) * w)
    cy = int(rng.uniform(0.55, 0.88) * h)
    rx, ry = int(rng.uniform(0.05, 0.12) * w), int(rng.uniform(0.03, 0.07) * h)
    overlay = img.copy()
    cv2.ellipse(overlay, (cx, cy), (rx, ry), rng.uniform(-20, 20), 0, 360, (25, 25, 25), -1)
    cv2.ellipse(overlay, (cx, cy), (int(rx * 0.6), int(ry * 0.6)), 0, 0, 360, (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.9, img, 0.1, 0, img)
    return _clip_box(cx - rx - 2, cy - ry - 2, cx + rx + 2, cy + ry + 2, w, h)


DRAWERS = {
    "fire": draw_fire,
    "smoke": draw_smoke,
    "fight": draw_fight,
    "assault": draw_fight,
    "suspicious_object": draw_suspicious,
    "abandoned_object": draw_suspicious,
    "flooding": draw_flooding,
    "overflow_bin": draw_bin,
    "road_damage": draw_road_damage,
}


def write_split(items: list[tuple[Path, str | None]], split_dir: Path) -> None:
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for src, label in items:
        dest = img_dir / src.name
        dest.write_bytes(src.read_bytes())
        (lbl_dir / f"{src.stem}.txt").write_text(label or "", encoding="utf-8")


def build_one(class_name: str, frames: list[Path], *, positives: int, negatives: int, seed: int) -> Path:
    rng = random.Random(seed)
    out = ROOT / "datasets" / class_name
    if out.exists():
        shutil.rmtree(out)
    drawer = DRAWERS[class_name]
    pick = frames[:]
    rng.shuffle(pick)
    need = positives + negatives
    if len(pick) < need:
        raise SystemExit(f"need {need} frames for {class_name}, have {len(pick)}")
    pos_src, neg_src = pick[:positives], pick[positives:need]

    pos_dir = out / "_positives"
    pos_dir.mkdir(parents=True, exist_ok=True)
    labeled: list[tuple[Path, str]] = []
    for i, src in enumerate(pos_src):
        img = cv2.imread(str(src))
        if img is None:
            continue
        x1, y1, x2, y2 = drawer(img, rng)
        hh, ww = img.shape[:2]
        dest = pos_dir / f"pos_{i:03d}_{src.stem}.jpg"
        cv2.imwrite(str(dest), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        labeled.append((dest, to_yolo(x1, y1, x2, y2, ww, hh)))

    negatives_list: list[tuple[Path, None]] = [(p, None) for p in neg_src]
    all_items = labeled + negatives_list
    rng.shuffle(all_items)
    n_val = max(6, int(len(all_items) * 0.2))
    write_split(all_items[n_val:], out / "train")
    write_split(all_items[:n_val], out / "val")

    (out / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {out.as_posix()}",
                "train: train/images",
                "val: val/images",
                "names:",
                f"  0: {class_name}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return out


def copy_test_photos(class_name: str, n: int = 4, seed: int = 7) -> list[Path]:
    rng = random.Random(seed + hash(class_name) % 10_000)
    src_dir = ROOT / "datasets" / class_name / "_positives"
    if not src_dir.is_dir():
        src_dir = ROOT / "datasets" / class_name / "train" / "images"
    files = sorted(src_dir.glob("*.jpg")) + sorted(src_dir.glob("*.jpeg"))
    if not files:
        return []
    rng.shuffle(files)
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    # drop old samples for this class
    for old in TEST_DIR.glob(f"test_{class_name}_*.jpg"):
        old.unlink()
    out = []
    for i, src in enumerate(files[:n], start=1):
        dest = TEST_DIR / f"test_{class_name}_{i:02d}.jpg"
        dest.write_bytes(src.read_bytes())
        out.append(dest)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RAW_DIR)
    ap.add_argument("--positives", type=int, default=40)
    ap.add_argument("--negatives", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-n", type=int, default=4)
    ap.add_argument(
        "--classes",
        nargs="*",
        default=list(CLASSES),
        help="subset of classes to build",
    )
    args = ap.parse_args()

    frames = sorted(args.raw.glob("*.jpeg")) + sorted(args.raw.glob("*.jpg"))
    if len(frames) < args.positives + args.negatives:
        raise SystemExit(f"raw frames missing under {args.raw} (have {len(frames)})")

    # also refresh manhole test copies from existing positives
    all_classes = ["open_manhole", *args.classes]
    for i, cls in enumerate(args.classes):
        if cls not in DRAWERS:
            raise SystemExit(f"unknown class: {cls}")
        out = build_one(
            cls,
            frames,
            positives=args.positives,
            negatives=args.negatives,
            seed=args.seed + i * 17,
        )
        tests = copy_test_photos(cls, n=args.test_n, seed=args.seed)
        print({"class": cls, "dataset": str(out), "test_photos": [p.name for p in tests]})

    if "open_manhole" in all_classes:
        mh = copy_test_photos("open_manhole", n=args.test_n, seed=args.seed)
        # keep legacy manhole_* names too if positives exist
        if mh:
            print({"class": "open_manhole", "test_photos": [p.name for p in mh]})


if __name__ == "__main__":
    main()
