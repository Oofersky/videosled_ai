"""Build YOLO dtp dataset from avariya_dt.zip without unpacking the archive.

Reads metadata CSV from the zip, streams one mp4 at a time to a temp file,
grabs the accident frame (+ optional neighbors), writes JPEG + YOLO label, deletes temp.

shortcut: one bbox from CSV at accident_frame; upgrade when full track labels are needed.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZIP = ROOT / "avariya_dt.zip"
DEFAULT_OUT = ROOT / "datasets" / "dtp"


def _norm_bbox(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float, float]:
    x1, x2 = sorted((float(x1), float(x2)))
    y1, y2 = sorted((float(y1), float(y2)))
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(1.0, x2), min(1.0, y2)
    if x2 - x1 < 1e-4 or y2 - y1 < 1e-4:
        raise ValueError("degenerate bbox")
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return cx, cy, x2 - x1, y2 - y1


def _to_yolo(x1: float, y1: float, x2: float, y2: float) -> str:
    cx, cy, bw, bh = _norm_bbox(x1, y1, x2, y2)
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _read_rows(zf: zipfile.ZipFile) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    real = list(csv.DictReader(io.StringIO(zf.read("metadata-real.csv").decode("utf-8"))))
    for r in real:
        r["_source"] = "real"
        r["_video"] = r["path"]
        rows.append(r)
    syn = list(csv.DictReader(io.StringIO(zf.read("metadata-synthetic.csv").decode("utf-8"))))
    for r in syn:
        r["_source"] = "synthetic"
        r["_video"] = r["rgb_path"]
        rows.append(r)
    return rows


def _pick(rows: list[dict[str, str]], *, n: int, seed: int, prefer_real: float) -> list[dict[str, str]]:
    rng = random.Random(seed)
    real = [r for r in rows if r["_source"] == "real"]
    syn = [r for r in rows if r["_source"] == "synthetic"]
    rng.shuffle(real)
    rng.shuffle(syn)
    n_real = min(len(real), int(round(n * prefer_real)))
    n_syn = min(len(syn), max(0, n - n_real))
    # если real мало — добираем synthetic
    if n_real + n_syn < n:
        n_syn = min(len(syn), n - n_real)
    picked = real[:n_real] + syn[:n_syn]
    rng.shuffle(picked)
    return picked[:n]


def _extract_frames(
    zf: zipfile.ZipFile,
    member: str,
    frame_idx: int,
    *,
    neighbors: int,
) -> list[tuple[int, object]]:
    """Stream zip member → temp mp4 → few frames → delete. One video in memory/disk at a time."""
    if member not in zf.namelist():
        return []
    indices = sorted({max(0, frame_idx + d) for d in range(-neighbors, neighbors + 1)})
    frames: list[tuple[int, "cv2.Mat"]] = []
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        with zf.open(member, "r") as src:
            shutil.copyfileobj(src, tmp, length=1024 * 1024)
    cap = None
    try:
        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            return []
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        for idx in indices:
            if total > 0:
                idx = min(idx, total - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                frames.append((idx, frame))
    finally:
        if cap is not None:
            cap.release()
        tmp_path.unlink(missing_ok=True)
    return frames


def _clear_split_images(out: Path) -> None:
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            d = out / split / sub
            if not d.is_dir():
                continue
            for p in d.iterdir():
                if p.is_file():
                    p.unlink()


def build(
    zip_path: Path,
    out: Path,
    *,
    n: int = 80,
    seed: int = 42,
    neighbors: int = 0,
    prefer_real: float = 0.7,
    replace: bool = True,
) -> dict:
    if not zip_path.is_file():
        raise FileNotFoundError(f"zip not found: {zip_path}")
    if n < 8:
        raise ValueError("--n must be >= 8")
    neighbors = max(0, min(2, int(neighbors)))

    out.mkdir(parents=True, exist_ok=True)
    if replace:
        _clear_split_images(out)

    manifest: list[dict] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        rows = _read_rows(zf)
        picked = _pick(rows, n=n, seed=seed, prefer_real=prefer_real)
        for i, row in enumerate(picked):
            video = row["_video"]
            try:
                frame_i = int(float(row["accident_frame"]))
                label = _to_yolo(row["x1"], row["y1"], row["x2"], row["y2"])
            except (KeyError, TypeError, ValueError):
                continue
            grabbed = _extract_frames(zf, video, frame_i, neighbors=neighbors)
            if not grabbed:
                continue
            for j, (fidx, img) in enumerate(grabbed):
                split = "val" if (i % 5 == 4) else "train"
                stem = f"dtp_{i:04d}_f{fidx}_{row['_source']}_{Path(video).stem}"[:120]
                img_dir = out / split / "images"
                lbl_dir = out / split / "labels"
                img_dir.mkdir(parents=True, exist_ok=True)
                lbl_dir.mkdir(parents=True, exist_ok=True)
                img_path = img_dir / f"{stem}.jpg"
                # downsample slightly to save RAM/disk during train
                h, w = img.shape[:2]
                if max(h, w) > 1280:
                    scale = 1280 / max(h, w)
                    img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(img_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                (lbl_dir / f"{stem}.txt").write_text(label + "\n", encoding="utf-8")
                del img
                manifest.append(
                    {
                        "stem": stem,
                        "split": split,
                        "video": video,
                        "frame": fidx,
                        "source": row["_source"],
                        "type": row.get("type"),
                    }
                )
            if (i + 1) % 10 == 0:
                print(f"… {i + 1}/{len(picked)} clips")

    (out / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {out.resolve().as_posix()}",
                "train: train/images",
                "val: val/images",
                "names:",
                "  0: dtp",
                "",
            ]
        ),
        encoding="utf-8",
    )
    meta = {
        "zip": str(zip_path.resolve()),
        "frames": len(manifest),
        "clips_requested": n,
        "neighbors": neighbors,
        "seed": seed,
        "prefer_real": prefer_real,
        "train": sum(1 for m in manifest if m["split"] == "train"),
        "val": sum(1 for m in manifest if m["split"] == "val"),
        "note": "streamed from zip; archive not extracted",
    }
    (out / "manifest_zip.json").write_text(
        json.dumps({"meta": meta, "items": manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(meta)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n", type=int, default=80, help="how many videos (clips)")
    ap.add_argument("--neighbors", type=int, default=0, help="extra frames ±N around accident")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prefer-real", type=float, default=0.7)
    ap.add_argument("--keep-old", action="store_true", help="do not clear existing train/val images")
    args = ap.parse_args()
    build(
        args.zip,
        args.out,
        n=args.n,
        seed=args.seed,
        neighbors=args.neighbors,
        prefer_real=args.prefer_real,
        replace=not args.keep_old,
    )


if __name__ == "__main__":
    main()
