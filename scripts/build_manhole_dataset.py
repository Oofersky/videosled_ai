"""Build YOLO dataset for open_manhole from camera tar frames + synthetic holes.

shortcut: no human labels in tar → paste domain-randomized open manholes on real CCTV;
upgrade when real annotated manholes exist.
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
import tarfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TAR = ROOT.parent / "dataset_camera.tar"
NAME_RE = re.compile(r"^(.*)_(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{2})\.jpeg$")


def draw_open_manhole(img: np.ndarray, rng: random.Random) -> tuple[int, int, int, int]:
    h, w = img.shape[:2]
    # Prefer lower/mid road belt of CCTV frames.
    cx = int(rng.uniform(0.25, 0.75) * w)
    cy = int(rng.uniform(0.55, 0.88) * h)
    rx = int(rng.uniform(0.035, 0.08) * w)
    ry = int(rx * rng.uniform(0.45, 0.75))  # perspective oval

    overlay = img.copy()
    # Rim
    cv2.ellipse(overlay, (cx, cy), (rx, ry), 0, 0, 360, (70, 70, 75), -1)
    cv2.ellipse(overlay, (cx, cy), (rx, ry), 0, 0, 360, (40, 40, 42), max(2, rx // 12))
    # Open shaft
    inner = (max(4, int(rx * 0.72)), max(3, int(ry * 0.72)))
    cv2.ellipse(overlay, (cx, cy), inner, 0, 0, 360, (8, 8, 10), -1)
    # Soft shadow under rim
    cv2.ellipse(overlay, (cx, cy + max(2, ry // 5)), (rx, max(3, ry // 3)), 0, 0, 360, (20, 20, 20), -1)
    alpha = rng.uniform(0.82, 0.95)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    x1, y1 = max(0, cx - rx - 2), max(0, cy - ry - 2)
    x2, y2 = min(w - 1, cx + rx + 2), min(h - 1, cy + ry + 2)
    return x1, y1, x2, y2


def draw_ajar_manhole(img: np.ndarray, rng: random.Random) -> tuple[int, int, int, int]:
    """Приоткрытый люк: сдвинутая крышка + часть шахты."""
    h, w = img.shape[:2]
    cx = int(rng.uniform(0.25, 0.75) * w)
    cy = int(rng.uniform(0.55, 0.88) * h)
    rx = int(rng.uniform(0.035, 0.08) * w)
    ry = int(rx * rng.uniform(0.45, 0.75))
    overlay = img.copy()
    inner = (max(4, int(rx * 0.7)), max(3, int(ry * 0.7)))
    cv2.ellipse(overlay, (cx, cy), (rx, ry), 0, 0, 360, (55, 55, 58), -1)
    cv2.ellipse(overlay, (cx, cy), inner, 0, 0, 360, (10, 10, 12), -1)
    ox = int(rx * rng.uniform(0.55, 1.05) * rng.choice([-1, 1]))
    oy = int(ry * rng.uniform(-0.25, 0.45))
    lid = (max(4, int(rx * 0.95)), max(3, int(ry * 0.95)))
    cv2.ellipse(overlay, (cx + ox, cy + oy), lid, rng.uniform(-25, 25), 0, 360, (90, 95, 100), -1)
    cv2.ellipse(overlay, (cx + ox, cy + oy), lid, 0, 0, 360, (45, 48, 50), max(2, rx // 14))
    cv2.ellipse(overlay, (cx + ox // 3, cy), (max(3, rx // 3), max(2, ry // 2)), 0, 0, 360, (5, 5, 6), -1)
    alpha = rng.uniform(0.85, 0.96)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    xs = [cx - rx, cx + rx, cx + ox - lid[0], cx + ox + lid[0]]
    ys = [cy - ry, cy + ry, cy + oy - lid[1], cy + oy + lid[1]]
    return max(0, min(xs) - 2), max(0, min(ys) - 2), min(w - 1, max(xs) + 2), min(h - 1, max(ys) + 2)


def to_yolo(x1, y1, x2, y2, w, h) -> str:
    cx = ((x1 + x2) / 2) / w
    cy = ((y1 + y2) / 2) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def collect_names(tar_path: Path, limit: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    prefer_hours = {9, 11, 13, 15, 17}
    candidates = []
    with tarfile.open(tar_path, "r:") as tar:
        for member in tar:
            if not member.isfile() or not member.name.lower().endswith(".jpeg"):
                continue
            match = NAME_RE.fullmatch(Path(member.name).name)
            if not match:
                continue
            camera, hour = match.group(1), int(match.group(5))
            site = camera.split("#")[0] if "#" in camera else "NUMERIC"
            if hour in prefer_hours and site in {
                "GUSEV", "BAGRATION", "GVARDEISK", "LESNAYA3A", "JUBILEINAYA6", "NUMERIC"
            }:
                candidates.append((member.name, camera))
    rng.shuffle(candidates)
    selected = []
    cameras = set()
    deferred = []
    for name, camera in candidates:
        if camera in cameras:
            deferred.append(name)
            continue
        selected.append(name)
        cameras.add(camera)
        if len(selected) >= limit:
            return selected
    selected.extend(deferred[: max(0, limit - len(selected))])
    return selected


def extract_selected(tar_path: Path, names: list[str], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(names)
    paths = []
    with tarfile.open(tar_path, "r:") as tar:
        for member in tar:
            if member.name not in wanted or not member.isfile():
                continue
            source = tar.extractfile(member)
            if source is None:
                continue
            dest = out_dir / f"{len(paths):06d}_{Path(member.name).name.replace('#', '_')}"
            with source, dest.open("xb") as dst:
                shutil.copyfileobj(source, dst, length=1024 * 1024)
            paths.append(dest)
            if len(paths) >= len(wanted):
                break
    return paths


def write_split(images: list[tuple[Path, str | None]], split_dir: Path) -> None:
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for src, label in images:
        dest = img_dir / src.name
        if src.resolve() != dest.resolve():
            dest.write_bytes(src.read_bytes())
        (lbl_dir / f"{src.stem}.txt").write_text(label or "", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", type=Path, default=DEFAULT_TAR)
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "open_manhole")
    ap.add_argument("--positives", type=int, default=72)
    ap.add_argument("--negatives", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.tar.is_file():
        raise SystemExit(f"tar not found: {args.tar}")
    if args.positives < 1 or args.negatives < 1:
        raise SystemExit("--positives and --negatives must be at least 1")
    if args.positives + args.negatives < 10:
        raise SystemExit("at least 10 source frames are needed for a train/validation split")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"output directory is not empty; choose a new --out: {args.out}")

    rng = random.Random(args.seed)
    raw_dir = args.out / "_raw"
    need = args.positives + args.negatives
    print(f"collecting {need} frames from {args.tar.name} …")
    names = collect_names(args.tar, need * 2, args.seed)  # oversample; some extract may miss
    paths = extract_selected(args.tar, names, raw_dir)
    if len(paths) < need:
        raise SystemExit(f"extracted only {len(paths)} frames, need {need}")
    # Keep each source frame in one split so synthetic variants cannot leak across validation.
    rng.shuffle(paths)
    pos_src = paths[: args.positives]
    neg_src = paths[args.positives : args.positives + args.negatives]

    pos_dir = args.out / "_positives"
    pos_dir.mkdir(parents=True, exist_ok=True)
    labeled: list[tuple[Path, str]] = []
    for i, src in enumerate(pos_src):
        img = cv2.imread(str(src))
        if img is None:
            continue
        x1, y1, x2, y2 = draw_open_manhole(img, rng)
        h, w = img.shape[:2]
        out = pos_dir / f"pos_{i:03d}_{src.stem}.jpg"
        cv2.imwrite(str(out), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        labeled.append((out, to_yolo(x1, y1, x2, y2, w, h)))

    negatives: list[tuple[Path, None]] = [(p, None) for p in neg_src]
    all_items = labeled + negatives
    rng.shuffle(all_items)
    n_val = min(len(all_items) - 1, max(1, int(len(all_items) * 0.2)))
    val_items = all_items[:n_val]
    train_items = all_items[n_val:]

    write_split(train_items, args.out / "train")
    write_split(val_items, args.out / "val")

    data_yaml = args.out / "data.yaml"
    args.out.mkdir(parents=True, exist_ok=True)
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {args.out.as_posix()}",
                "train: train/images",
                "val: val/images",
                "names:",
                "  0: open_manhole",
                "",
            ]
        ),
        encoding="utf-8",
    )
    meta = {
        "positives": len(labeled),
        "negatives": len(negatives),
        "train": len(train_items),
        "val": len(val_items),
        "note": "synthetic open_manhole on real CCTV; class focus only",
    }
    print(meta)
    print("wrote", data_yaml)


if __name__ == "__main__":
    main()
