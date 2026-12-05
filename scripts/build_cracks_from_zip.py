"""Build YOLO road_crack dataset from cracks_road.zip without unpacking.

Zip already has dataset/dataset/train|valid/{images,labels}.
COCO/YOLO ids in archive: 0=pothole, 1=cracks, 2=open_manhole.
We keep only cracks → remap to class 0 for single-class road_crack.

shortcut: stream members one-by-one; upgrade to multi-class pothole+cracks later.
"""

from __future__ import annotations

import argparse
import json
import random
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZIP = ROOT / "cracks_road.zip"
DEFAULT_OUT = ROOT / "datasets" / "road_crack"

# YOLO id inside zip → keep only cracks
CRACK_ID = "1"


def _pairs(zf: zipfile.ZipFile, split: str) -> list[tuple[str, str]]:
    """Return (image_member, label_member) for split train|valid."""
    names = {n.replace("\\", "/") for n in zf.namelist()}
    img_prefix = f"dataset/dataset/{split}/images/"
    lbl_prefix = f"dataset/dataset/{split}/labels/"
    out: list[tuple[str, str]] = []
    for n in names:
        if not n.startswith(img_prefix):
            continue
        low = n.lower()
        if not low.endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue
        if "desktop.ini" in low:
            continue
        stem = Path(n).stem
        lbl = f"{lbl_prefix}{stem}.txt"
        if lbl not in names:
            continue
        out.append((n, lbl))
    return out


def _crack_label(raw: str) -> str | None:
    lines = []
    for line in raw.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        if parts[0] != CRACK_ID:
            continue
        # remap cracks → 0
        lines.append("0 " + " ".join(parts[1:5]))
    if not lines:
        return None
    return "\n".join(lines) + "\n"


def build(
    zip_path: Path,
    out: Path,
    *,
    n_train: int = 400,
    n_val: int = 80,
    seed: int = 42,
    replace: bool = True,
) -> dict:
    if not zip_path.is_file():
        raise FileNotFoundError(f"zip not found: {zip_path}")
    out.mkdir(parents=True, exist_ok=True)
    if replace:
        for split in ("train", "val"):
            for sub in ("images", "labels"):
                d = out / split / sub
                if d.is_dir():
                    for p in d.iterdir():
                        if p.is_file():
                            p.unlink()

    rng = random.Random(seed)
    manifest: list[dict] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for split_src, split_dst, limit in (
            ("train", "train", n_train),
            ("valid", "val", n_val),
        ):
            pairs = _pairs(zf, split_src)
            usable: list[tuple[str, str, str]] = []
            for img_m, lbl_m in pairs:
                raw = zf.read(lbl_m).decode("utf-8", "replace")
                label = _crack_label(raw)
                if not label:
                    continue
                usable.append((img_m, lbl_m, label))
            rng.shuffle(usable)
            usable = usable[: max(0, int(limit))]
            img_dir = out / split_dst / "images"
            lbl_dir = out / split_dst / "labels"
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            for i, (img_m, _lbl_m, label) in enumerate(usable):
                stem = f"crack_{split_dst}_{i:04d}_{Path(img_m).stem}"[:100]
                ext = Path(img_m).suffix.lower() or ".jpg"
                (img_dir / f"{stem}{ext}").write_bytes(zf.read(img_m))
                (lbl_dir / f"{stem}.txt").write_text(label, encoding="utf-8")
                manifest.append(
                    {"stem": stem, "split": split_dst, "src": img_m, "class": "road_crack"}
                )
            print(f"{split_dst}: {len(usable)} crack frames")

    (out / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {out.resolve().as_posix()}",
                "train: train/images",
                "val: val/images",
                "names:",
                "  0: road_crack",
                "",
            ]
        ),
        encoding="utf-8",
    )
    meta = {
        "zip": str(zip_path.resolve()),
        "frames": len(manifest),
        "train": sum(1 for m in manifest if m["split"] == "train"),
        "val": sum(1 for m in manifest if m["split"] == "val"),
        "n_train": n_train,
        "n_val": n_val,
        "seed": seed,
        "note": "cracks only (zip id 1→0); archive not extracted",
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
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--n-val", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-old", action="store_true")
    args = ap.parse_args()
    build(
        args.zip,
        args.out,
        n_train=args.n_train,
        n_val=args.n_val,
        seed=args.seed,
        replace=not args.keep_old,
    )


if __name__ == "__main__":
    main()
