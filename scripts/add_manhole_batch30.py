"""Add ~30 open + ajar manhole samples into open_manhole train/val.

Sources:
  1) 30 new CCTV frames from dataset_camera.tar (not already in _raw)
     with synthetic open / ajar lids (known YOLO boxes — domain match).
  2) optional Openverse CC photos (kept only if finetune finds a box).

shortcut: synthetic ajar on CCTV until real city labels exist.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import tarfile
import urllib.request
from pathlib import Path

import cv2

import build_manhole_dataset as bmd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datasets" / "open_manhole"
RAW = OUT / "_raw"
EXTRA = OUT / "_extra30"
TAR = ROOT.parent / "dataset_camera.tar"
NAME_RE = bmd.NAME_RE


def existing_raw_suffixes() -> set[str]:
    out = set()
    for p in RAW.glob("*"):
        if not p.is_file():
            continue
        name = p.name
        # 000012_GUSEV_5_....jpeg → GUSEV_5_....jpeg
        if "_" in name and name.split("_", 1)[0].isdigit():
            name = name.split("_", 1)[1]
        out.add(name.replace("#", "_"))
    return out


def pick_new_tar_names(limit: int, seed: int) -> list[str]:
    have = existing_raw_suffixes()
    rng = random.Random(seed)
    prefer_hours = {9, 11, 13, 15, 17}
    candidates: list[str] = []
    with tarfile.open(TAR, "r:") as tar:
        for member in tar:
            if not member.isfile() or not member.name.lower().endswith(".jpeg"):
                continue
            base = Path(member.name).name
            match = NAME_RE.fullmatch(base)
            if not match:
                continue
            hour = int(match.group(5))
            if hour not in prefer_hours:
                continue
            key = base.replace("#", "_")
            if key in have:
                continue
            candidates.append(member.name)
    rng.shuffle(candidates)
    return candidates[:limit]


def extract_names(names: list[str], dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    wanted = set(names)
    paths: list[Path] = []
    with tarfile.open(TAR, "r:") as tar:
        for member in tar:
            if member.name not in wanted or not member.isfile():
                continue
            src = tar.extractfile(member)
            if src is None:
                continue
            out = dest / f"raw_{len(paths):03d}_{Path(member.name).name.replace('#', '_')}"
            with src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            paths.append(out)
            if len(paths) >= len(wanted):
                break
    return paths


def write_labeled(img: np.ndarray, label: str, stem: str, split: str) -> None:
    img_dir = OUT / split / "images"
    lbl_dir = OUT / split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    path = img_dir / f"{stem}.jpg"
    cv2.imwrite(str(path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    (lbl_dir / f"{stem}.txt").write_text(label + "\n", encoding="utf-8")
    EXTRA.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, EXTRA / path.name)
    (EXTRA / f"{stem}.txt").write_text(label + "\n", encoding="utf-8")


def fetch_openverse(n: int, seed: int) -> list[tuple[str, str]]:
    """Return (url, title) candidates."""
    import urllib.parse

    queries = [
        "open manhole cover street",
        "open manhole road",
        "uncovered manhole",
        "manhole without cover",
    ]
    seen = set()
    items: list[tuple[str, str]] = []
    for q in queries:
        url = (
            "https://api.openverse.org/v1/images/?"
            + urllib.parse.urlencode(
                {"q": q, "page_size": 20, "license": "cc0,pdm,by,by-sa"}
            )
        )
        req = urllib.request.Request(url, headers={"User-Agent": "icookie-hackathon/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for row in data.get("results") or []:
            u = row.get("url") or ""
            if not u or u in seen:
                continue
            title = (row.get("title") or "").lower()
            # skip obvious non-hole
            if any(x in title for x in ("instruction", "sign", "poster", "map")):
                continue
            seen.add(u)
            items.append((u, row.get("title") or "manhole"))
    rng = random.Random(seed)
    rng.shuffle(items)
    return items[:n]


def try_label_with_model(path: Path, threshold: float = 0.45) -> str | None:
    try:
        from ultralytics import YOLO
    except ImportError:
        return None
    weights = ROOT / "models" / "open_manhole.pt"
    if not weights.is_file():
        weights = ROOT / "models" / "city_hazards.pt"
    if not weights.is_file():
        return None
    model = YOLO(str(weights))
    pred = model.predict(str(path), verbose=False, conf=threshold)[0]
    if pred.boxes is None or len(pred.boxes) == 0:
        return None
    # take highest conf box as open_manhole
    best = max(pred.boxes, key=lambda b: float(b.conf.item()))
    if float(best.conf.item()) < threshold:
        return None
    x1, y1, x2, y2 = [float(v) for v in best.xyxy[0].tolist()]
    h, w = pred.orig_shape
    return bmd.to_yolo(x1, y1, x2, y2, w, h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20260404)
    ap.add_argument("--openverse", type=int, default=12, help="try this many web photos")
    args = ap.parse_args()
    if not TAR.is_file():
        raise SystemExit(f"tar not found: {TAR}")

    EXTRA.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    need_raw = args.n
    print(f"picking {need_raw} new frames from {TAR.name} …")
    names = pick_new_tar_names(need_raw + 10, args.seed)
    raws = extract_names(names, EXTRA / "_cctv_src")
    if len(raws) < args.n:
        raise SystemExit(f"extracted only {len(raws)} new frames")
    raws = raws[: args.n]

    meta = []
    for i, src in enumerate(raws):
        img = cv2.imread(str(src))
        if img is None:
            continue
        ajar = i % 2 == 1
        if ajar:
            box = bmd.draw_ajar_manhole(img, random.Random(args.seed + i * 13))
            kind = "ajar"
        else:
            box = bmd.draw_open_manhole(img, random.Random(args.seed + i * 13))
            kind = "open"
        h, w = img.shape[:2]
        label = bmd.to_yolo(*box, w, h)
        split = "val" if i % 6 == 5 else "train"
        stem = f"extra30_{i:02d}_{kind}_{src.stem[-40:]}"
        write_labeled(img, label, stem, split)
        meta.append({"stem": stem, "kind": kind, "split": split, "source": src.name})

    web_ok = 0
    for j, (url, title) in enumerate(fetch_openverse(args.openverse, args.seed)):
        try:
            dest = EXTRA / f"web_{j:02d}.jpg"
            req = urllib.request.Request(url, headers={"User-Agent": "icookie-hackathon/1.0"})
            with urllib.request.urlopen(req, timeout=40) as resp:
                dest.write_bytes(resp.read())
            img = cv2.imread(str(dest))
            if img is None or min(img.shape[:2]) < 120:
                dest.unlink(missing_ok=True)
                continue
            label = try_label_with_model(dest)
            if not label:
                # keep as unlabeled candidate for manual review
                (EXTRA / "web_unlabeled.txt").open("a", encoding="utf-8").write(
                    f"{dest.name}\t{title}\t{url}\n"
                )
                continue
            stem = f"extra30_web_{web_ok:02d}"
            write_labeled(img, label, stem, "train")
            meta.append({"stem": stem, "kind": "web", "split": "train", "source": url, "title": title})
            web_ok += 1
        except Exception as exc:  # noqa: BLE001
            print("web skip", j, exc)

    (EXTRA / "manifest.json").write_text(
        json.dumps({"count": len(meta), "items": meta}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print({"added": len(meta), "cctv": args.n, "web_labeled": web_ok, "out": str(EXTRA)})


if __name__ == "__main__":
    main()
