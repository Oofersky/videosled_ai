"""Прогон статичных фото через YOLO → JPEG с рамкой + tl_*.json."""
from __future__ import annotations

import json
from pathlib import Path

import cv2

from detect_video import _draw_dets_bgr, analyze_bgr

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "fixtures" / "photos"
OUT = SRC / "annotated"
KEEP = {"dtp", "road_crack", "road_damage", "fire", "smoke"}

JOBS = [
    # stem, model key, thr
    ("dtp_mira_01", "dtp", 0.45),
    ("dtp_mira_02", "dtp", 0.45),
    ("crack_bag_01", "road_crack", 0.12),
    ("crack_bag_02", "road_crack", 0.12),
    ("crack_bag_03", "road_crack", 0.12),
    ("fire_chern_01", "fire", 0.15),
    ("smoke_sov_01", "smoke", 0.15),
]


def _weights(kind: str) -> Path:
    name = {
        "dtp": "dtp.pt",
        "road_crack": "road_crack.pt",
        "fire": "dtp_effects.pt",
        "smoke": "dtp_effects.pt",
    }.get(kind, "dtp.pt")
    p = ROOT / "models" / name
    assert p.is_file(), p
    return p


def run_one(stem: str, kind: str, thr: float) -> None:
    src = SRC / f"{stem}.jpg"
    assert src.is_file(), src
    fr = cv2.imread(str(src))
    assert fr is not None, src
    r = analyze_bgr(fr, threshold=thr, weights=_weights(kind), skip_obstruction=True, include_context=False)
    dets = [d for d in r["detections"] if d["class"] in KEEP]
    # на фото ситуации — одна лучшая рамка, без роя ложных
    if dets:
        top = max(dets, key=lambda d: d["confidence"])
        dets = [top]
    out = fr.copy()
    if dets:
        _draw_dets_bgr(out, dets)
    OUT.mkdir(parents=True, exist_ok=True)
    jpg = OUT / f"snap_{stem}.jpg"
    cv2.imwrite(str(jpg), out, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    conf = max((d["confidence"] for d in dets), default=0.0)
    tl = {
        "width": int(out.shape[1]),
        "height": int(out.shape[0]),
        "fps": 1,
        "mode": "photo",
        "focus_sec": 0,
        "best_t": 0,
        "best_confidence": conf,
        "snapshot_url": f"/fixtures/photos/annotated/{jpg.name}",
        "seconds": [],
        "detections": dets,
    }
    (OUT / f"tl_{stem}.json").write_text(json.dumps(tl, ensure_ascii=False), encoding="utf-8")
    print(f"OK {stem} dets={len(dets)} conf={conf:.3f} → {jpg.name}")


def main() -> None:
    for stem, kind, thr in JOBS:
        run_one(stem, kind, thr)
    for stem, _, _ in JOBS:
        assert (OUT / f"snap_{stem}.jpg").stat().st_size > 1000


if __name__ == "__main__":
    main()
