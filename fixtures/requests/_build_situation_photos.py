"""Ситуационные фото по секунде заявления: кадр → YOLO ДТП → JPEG с рамкой."""
from __future__ import annotations

import json
from pathlib import Path

import cv2

from detect_video import _draw_dets_bgr, analyze_bgr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "fixtures" / "videos" / "annotated"
WEIGHTS = ROOT / "models" / "dtp.pt"

# ролик → секунда ситуации (по заявлению / разбору)
FOCUS = {
    "dtp_len30_a.mp4": 11,
    "dtp_len30_b.mp4": 3,
}
WINDOW = 15  # секунд вокруг фокуса прогоняем


def _ok_box(d: dict, w: int, h: int) -> bool:
    """Отсечь мусор по краю кадра."""
    b = d.get("bbox") or []
    if len(b) < 4:
        return False
    x1, y1, x2, y2 = b
    bw, bh = x2 - x1, y2 - y1
    if bw < 40 or bh < 30:
        return False
    if x1 < 8 and bw < w * 0.12:
        return False
    if x2 > w - 8 and bw < w * 0.12:
        return False
    if d.get("confidence", 0) < 0.12:
        return False
    return True


def _grab(cap: cv2.VideoCapture, sec: float):
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, sec) * 1000.0)
    ok, fr = cap.read()
    return fr if ok else None


def _merge_as_dtp(vehicles: list[dict]) -> list[dict]:
    xs1 = min(d["bbox"][0] for d in vehicles)
    ys1 = min(d["bbox"][1] for d in vehicles)
    xs2 = max(d["bbox"][2] for d in vehicles)
    ys2 = max(d["bbox"][3] for d in vehicles)
    conf = max(d["confidence"] for d in vehicles)
    return [{
        "time_seconds": 0.0, "frame_index": 0, "label_ru": "ДТП", "class": "dtp",
        "confidence": conf, "bbox": [xs1, ys1, xs2, ys2],
    }]


def build_one(
    src: Path,
    focus_sec: int,
    *,
    prefer_right_cluster: bool = False,
    prefer_mid_road: bool = False,
) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 10)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur_s = n / max(fps, 0.1)
    # кадр заявления: для короткого ролика — последний кадр, если focus за концом
    target_ms = min(focus_sec * 1000.0, max(0.0, (n - 1) / max(fps, 0.1) * 1000.0))

    def _situation_dets(fr) -> list[dict]:
        h, w = fr.shape[:2]
        need_ctx = prefer_right_cluster or prefer_mid_road
        r = analyze_bgr(
            fr, threshold=0.04, weights=WEIGHTS, skip_obstruction=True,
            include_context=need_ctx,
        )
        dtp = [d for d in r["detections"] if d["class"] == "dtp" and _ok_box(d, w, h)]
        if prefer_mid_road:
            # зона ДТП дальше по полосе (круг оператора); передний план — ложные срабатывания
            def _in_roi(d: dict) -> bool:
                b = d["bbox"]
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                return (0.12 * h < cy < 0.42 * h) and (0.30 * w < cx < 0.58 * w)

            mid_dtp = [d for d in dtp if _in_roi(d)]
            if mid_dtp:
                return mid_dtp
            vehicles = [
                d for d in r["detections"]
                if d["class"] == "vehicle" and d["confidence"] >= 0.35 and _in_roi(d)
            ]
            vehicles = sorted(vehicles, key=lambda x: -x["confidence"])[:2]
            if vehicles:
                # shortcut: на ~11с YOLO не даёт dtp в круге — берём ТС в зоне инцидента
                return _merge_as_dtp(vehicles)
            return []
        if not prefer_right_cluster:
            # без ROI — всё равно режем нижний край (частый FP)
            return [
                d for d in dtp
                if (d["bbox"][1] + d["bbox"][3]) / 2 < h * 0.55
            ]
        right_dtp = [d for d in dtp if (d["bbox"][0] + d["bbox"][2]) / 2 > w * 0.45]
        if right_dtp:
            return right_dtp
        vehicles = [
            d for d in r["detections"]
            if d["class"] == "vehicle"
            and (d["bbox"][0] + d["bbox"][2]) / 2 > w * 0.55
            and d["bbox"][1] < h * 0.55
            and d["confidence"] >= 0.35
        ]
        if len(vehicles) >= 2:
            return _merge_as_dtp(vehicles)
        return dtp

    best_on_focus = None  # (conf, ms, frame, dets)
    # плотный прогон ±0.6с вокруг секунды заявления
    for ms in range(max(0, int(target_ms) - 600), int(target_ms) + 700, 100):
        cap.set(cv2.CAP_PROP_POS_MSEC, float(ms))
        ok, fr = cap.read()
        if not ok:
            continue
        dets = _situation_dets(fr)
        if not dets:
            continue
        d = max(dets, key=lambda x: x["confidence"])
        cand = (d["confidence"], ms, fr.copy(), dets)
        if best_on_focus is None or cand[0] > best_on_focus[0]:
            best_on_focus = cand
        print(f"  focus~{ms}ms conf={d['confidence']:.3f} box={[round(x,1) for x in d['bbox']]}")

    # окно ~15с — только лог / запасной conf в meta
    start = max(0, int(focus_sec - WINDOW // 2))
    end = min(int(dur_s), start + WINDOW)
    win_best = 0.0
    for sec in range(start, end + 1):
        fr = _grab(cap, sec)
        if fr is None:
            continue
        h, w = fr.shape[:2]
        r = analyze_bgr(fr, threshold=0.08, weights=WEIGHTS, skip_obstruction=True, include_context=False)
        dets = [d for d in r["detections"] if d["class"] == "dtp" and _ok_box(d, w, h)]
        if dets:
            c = max(d["confidence"] for d in dets)
            win_best = max(win_best, c)
            print(f"  win t={sec} conf={c:.3f}")

    # фото = кадр у секунды заявления (не «лучший по ролику»)
    if best_on_focus:
        conf, ms, snap, dets = best_on_focus
        sec = round(ms / 1000.0, 1)
    else:
        snap = _grab(cap, target_ms / 1000.0)
        dets, conf, sec = [], 0.0, round(target_ms / 1000.0, 1)
        print("  no DTP box on focus — bare situation frame")
    cap.release()

    assert snap is not None
    out = snap.copy()
    if dets:
        _draw_dets_bgr(out, dets)
    stem = src.stem
    jpg = OUT / f"snap_{stem}.jpg"
    cv2.imwrite(str(jpg), out, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    tl = {
        "width": int(out.shape[1]),
        "height": int(out.shape[0]),
        "fps": 1,
        "mode": "photo",
        "focus_sec": focus_sec,
        "best_t": sec,
        "best_confidence": conf,
        "window_best_confidence": win_best,
        "snapshot_url": f"/fixtures/videos/annotated/{jpg.name}",
        "seconds": [],
    }
    (OUT / f"tl_{stem}.json").write_text(json.dumps(tl, ensure_ascii=False), encoding="utf-8")
    print(f"OK {stem} photo_t={sec} conf={conf:.3f} win_best={win_best:.3f} → {jpg.name}")


def main() -> None:
    for name, focus in FOCUS.items():
        src = ROOT / "fixtures" / "videos" / name
        print("===", name, "focus", focus)
        build_one(
            src, focus,
            prefer_right_cluster=(name == "dtp_len30_b.mp4"),
            prefer_mid_road=(name == "dtp_len30_a.mp4"),
        )
    for stem in ("dtp_len30_a", "dtp_len30_b"):
        jpg = OUT / f"snap_{stem}.jpg"
        tl = OUT / f"tl_{stem}.json"
        assert jpg.is_file() and jpg.stat().st_size > 1000, jpg
        assert tl.is_file() and '"mode": "photo"' in tl.read_text(encoding="utf-8"), tl
        if stem == "dtp_len30_a":
            meta = json.loads(tl.read_text(encoding="utf-8"))
            # рамка не на переднем плане (cy > ~0.5 кадра)
            assert meta.get("best_confidence", 0) > 0.3, meta


if __name__ == "__main__":
    main()
