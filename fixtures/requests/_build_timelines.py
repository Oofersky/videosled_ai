"""Build 1fps DTP timelines (JSON) for stable player overlay."""
from pathlib import Path

import cv2

from detect_video import analyze_bgr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "fixtures" / "videos" / "annotated"
CLIPS = [
    ROOT / "fixtures" / "videos" / "dtp_len30_a.mp4",
    ROOT / "fixtures" / "videos" / "dtp_len30_b.mp4",
]
WEIGHTS = ROOT / "models" / "dtp.pt"


def build(src: Path) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 10)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = max(1, int(round(n / max(fps, 0.1))))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    from detect_video import _draw_dets_bgr

    seconds = []
    best_t, best_conf, best_dets, best_frame = -1, -1.0, [], None
    for sec in range(duration):
        cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000.0)
        ok, frame = cap.read()
        if not ok:
            break
        report = analyze_bgr(
            frame,
            threshold=0.25,  # слабый шум по краю кадра отсекаем
            weights=WEIGHTS,
            skip_obstruction=True,
            include_context=False,
        )
        dets = [
            {
                "class": d["class"],
                "label_ru": d.get("label_ru") or d["class"],
                "confidence": d["confidence"],
                "bbox": d["bbox"],
            }
            for d in (report.get("detections") or [])
            if d.get("class") in ("dtp", "road_crack", "road_damage")
        ]
        # без hold — только факт на этой секунде
        seconds.append({"t": sec, "detections": dets})
        for d in dets:
            if d["class"] == "dtp" and d["confidence"] > best_conf:
                best_conf = float(d["confidence"])
                best_t = sec
                best_dets = dets
                best_frame = frame.copy()
    cap.release()
    import json

    snap_url = None
    if best_frame is not None and best_t >= 0:
        snap = best_frame
        _draw_dets_bgr(snap, best_dets)
        cv2.putText(
            snap, f"DTP {int(best_conf * 100)}%  t={best_t}s",
            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (89, 122, 255), 2, cv2.LINE_AA,
        )
        # русский текст через PIL не тянем — подпись на латинице в файле; UI покажет RU
        snap_path = OUT / f"snap_{src.stem}.jpg"
        cv2.imwrite(str(snap_path), snap, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        snap_url = f"/fixtures/videos/annotated/{snap_path.name}"

    dst = OUT / f"tl_{src.stem}.json"
    payload = {
        "width": w, "height": h, "fps": 1, "seconds": seconds,
        "best_t": best_t, "best_confidence": best_conf, "snapshot_url": snap_url,
    }
    dst.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    hits = sum(1 for s in seconds if s["detections"])
    print(f"OK {dst.name} sec={len(seconds)} hits={hits} best_t={best_t} snap={snap_url}")
    return dst


if __name__ == "__main__":
    for clip in CLIPS:
        build(clip)
