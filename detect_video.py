"""Find municipal hazards in a video using YOLO-World (no labels) or fine-tuned weights."""

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Поддерживаемые классы детекции.
CLASSES = {
    "dtp": "ДТП",
    "road_crack": "Трещина асфальта",
    "road_damage": "Повреждение дороги / яма",
    "fire": "Пожар / огонь",
    "smoke": "Дым",
    "camera_obstructed": "Камера закрыта / нет обзора",
    "fight": "Драка / конфликт",
}

# Open-vocab fallback — только классы, реально проверяемые в общем сценарии.
WORLD_PROMPTS: list[tuple[str, str]] = [
    ("dtp", "car accident"),
    ("road_crack", "asphalt road crack"),
]

ALIASES = {
    "dtp": "dtp",
    "car accident": "dtp",
    "traffic accident": "dtp",
    "car crash": "dtp",
    # HF Enos-123/traffic-accident-detection-yolo11x (MIT)
    "accident": "dtp",
    # HF Enos-123/accident-evaluator-yolov8x (MIT) — огонь/дым/тяжесть
    "detected-injury": "dtp",
    "detected_injury": "dtp",
    "high severity": "dtp",
    "medium severity": "dtp",
    "low severity": "dtp",
    "high": "dtp",
    "medium": "dtp",
    "low": "dtp",
    "fire": "fire",
    "smoke": "smoke",
    # HF vinothvikas1987/pothole-detection-yolov8 (Apache-2.0)
    "road_crack": "road_crack",
    "road crack": "road_crack",
    "asphalt crack": "road_crack",
    "asphalt road crack": "road_crack",
    "cracks": "road_crack",
    "crack": "road_crack",
    "longitudinal crack": "road_crack",
    "longitudinal_crack": "road_crack",
    "transverse crack": "road_crack",
    "transverse_crack": "road_crack",
    "alligator crack": "road_crack",
    "alligator_crack": "road_crack",
    "d00": "road_crack",
    "d10": "road_crack",
    "d20": "road_crack",
    "d40": "road_damage",
    "other": "road_damage",
    "road_damage": "road_damage",
    "road damage": "road_damage",
    "pothole": "road_damage",
    "camera_obstructed": "camera_obstructed",
    # HF AyushYele/Sentinel_Ai — драка / оружие / насилие
    "fight": "fight",
    "violence": "fight",
    "violent": "fight",
    "brawl": "fight",
    "assault": "fight",
    "weapon": "fight",  # в контексте городского инцидента — тоже эпизод для оператора
}

_WORLD_MODEL = None
_WORLD_PROMPTS_SET: tuple[str, ...] | None = None


def canonical(name):
    return ALIASES.get(str(name).strip().lower())


def detect_camera_obstruction(image) -> dict | None:
    """Heuristic: covered / blacked-out lens — no training needed.

    Night CCTV is dark but has edges/lights — not obstructed.
    Covered lens ≈ no structure (low Laplacian) + dark or flat fill.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    if image is None or getattr(image, "size", 0) == 0:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean = float(np.mean(gray))
    std = float(np.std(gray))
    p95 = float(np.percentile(gray, 95))
    lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # ночная улица: mean низкий, но есть фонари/контуры (lap/p95)
    no_detail = lap < 90.0
    covered_black = mean < 22.0 and p95 < 40.0 and no_detail
    covered_flat = std < 12.0 and mean < 70.0 and no_detail
    if not (covered_black or covered_flat):
        return None
    h, w = gray.shape[:2]
    pad = max(8, min(w, h) // 40)
    conf = 0.95 if covered_black else 0.82
    if covered_black and covered_flat:
        conf = 0.98
    return {
        "class": "camera_obstructed",
        "confidence": conf,
        "bbox": [float(pad), float(pad), float(w - pad - 1), float(h - pad - 1)],
    }


def score(value):
    if isinstance(value, bool):
        raise ValueError("confidence должен быть числом от 0 до 1")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence должен быть числом от 0 до 1") from exc
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError("confidence должен быть числом от 0 до 1")
    return round(number, 4)


def load_fixture(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("detections"), list):
        raise ValueError("fixture должен содержать массив detections")
    valid_items = []
    for item in data["detections"]:
        if not isinstance(item, dict):
            raise ValueError("fixture содержит некорректную запись")
        if canonical(item.get("class")) is None:
            if item.get("class") in {"open_manhole", "flooding"}:
                continue
            raise ValueError("fixture содержит неизвестный class")
        t = item.get("time_seconds")
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
            raise ValueError("time_seconds должен быть неотрицательным числом")
        score(item.get("confidence"))
        bbox = item.get("bbox")
        if bbox is not None and (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in bbox)
            or bbox[0] >= bbox[2] or bbox[1] >= bbox[3]
        ):
            raise ValueError("bbox должен иметь вид [x1, y1, x2, y2]")
        valid_items.append(item)
    return valid_items


def model_names(model):
    names = model.names
    return names.items() if isinstance(names, dict) else enumerate(names)


_PERSON_MODEL = None


def get_person_model():
    """COCO person (yolov8n) — уточняет боксы драки до людей."""
    global _PERSON_MODEL
    if _PERSON_MODEL is None:
        from ultralytics import YOLO

        for cand in (ROOT / "yolov8n.pt", ROOT / "models" / "yolov8n.pt", Path("yolov8n.pt")):
            if cand.is_file() and cand.stat().st_size > 1_000_000:
                _PERSON_MODEL = YOLO(str(cand))
                break
        else:
            _PERSON_MODEL = YOLO("yolov8n.pt")
    return _PERSON_MODEL


def _bbox_area_frac(bbox: list[float], width: int, height: int) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, (x2 - x1) * (y2 - y1)) / max(float(width * height), 1.0)


def refine_fight_person_boxes(image, detections: list[dict]) -> list[dict]:
    """Модель fight часто даёт бокс на весь кадр — заменяем на боксы людей."""
    fightish = [d for d in detections if d.get("class") == "fight"]
    other = [d for d in detections if d.get("class") != "fight"]
    if not fightish or image is None:
        return detections
    h, w = image.shape[:2]
    scene_conf = max(float(d.get("confidence") or 0) for d in fightish)
    tight = [d for d in fightish if _bbox_area_frac(d.get("bbox") or [0, 0, 0, 0], w, h) < 0.45]
    persons: list[dict] = []
    try:
        result = get_person_model().predict(
            image, verbose=False, conf=0.08, classes=[0], imgsz=960,
        )[0]
        for box in result.boxes:
            persons.append({
                "class": "fight",
                "label_ru": CLASSES["fight"],
                # conf сцены драки + детект человека
                "confidence": score(min(0.99, max(float(box.conf.item()), scene_conf * 0.65))),
                "bbox": [round(float(v), 1) for v in box.xyxy[0].tolist()],
            })
    except Exception:
        persons = []
    if persons:
        return other + persons
    if tight:
        return other + tight
    # сигнал «драка» оставляем для пайплайна; полнокадр на UI режется в _draw_dets_bgr
    return detections


def detect_yolo(model, image, *, conf: float = 0.01, include_context: bool = False):
    result = model.predict(image, verbose=False, conf=conf)[0]
    detections = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        raw_name = model.names[class_id] if isinstance(model.names, dict) else model.names[class_id]
        name = canonical(raw_name)
        if name is None and isinstance(raw_name, str) and raw_name in CLASSES:
            name = raw_name
        label_ru = None
        if name is None and include_context and isinstance(raw_name, str) and raw_name in CONTEXT_LABELS:
            name = raw_name
            label_ru = CONTEXT_LABELS[raw_name]
        if name is None:
            continue
        row = {
            "class": name,
            "confidence": score(box.conf.item()),
            "bbox": [round(float(v), 1) for v in box.xyxy[0].tolist()],
        }
        if label_ru:
            row["label_ru"] = label_ru
        detections.append(row)
    if any(d.get("class") == "fight" for d in detections):
        detections = refine_fight_person_boxes(image, detections)
    return detections


def get_world_model(weights: Path | str | None = None):
    """Lazy YOLO-World: open-vocab classes, no manual annotation."""
    global _WORLD_MODEL, _WORLD_PROMPTS_SET
    from ultralytics import YOLOWorld

    path = Path(weights) if weights else ROOT / "models" / "yolov8s-worldv2.pt"
    # stub/partial files (~25MB) look present but force a full re-download
    load = str(path) if path.is_file() and path.stat().st_size > 100_000_000 else "yolov8s-worldv2.pt"
    prompts = tuple(p for _, p in WORLD_PROMPTS)
    if _WORLD_MODEL is None or _WORLD_PROMPTS_SET != prompts:
        model = YOLOWorld(load)
        model.set_classes(list(prompts))
        # Remap names to our canonical ids for detect_yolo/canonical()
        names = {i: key for i, (key, _) in enumerate(WORLD_PROMPTS)}
        model.model.names = names
        if hasattr(model, "names"):
            try:
                object.__setattr__(model, "names", names)
            except Exception:
                pass
        _WORLD_MODEL = model
        _WORLD_PROMPTS_SET = prompts
        # keep a local copy if ultralytics dropped weights in cwd
        src = Path("yolov8s-worldv2.pt")
        if src.is_file() and src.stat().st_size > 100_000_000:
            path.parent.mkdir(parents=True, exist_ok=True)
            import shutil

            shutil.copy2(src, path)
    return _WORLD_MODEL


CLASS_MIN_CONF = {
    "dtp": 0.45,  # ниже — ложные ДТП (машины/знаки/пешеходы)
    "road_crack": 0.15,
    "fire": 0.2,
    "smoke": 0.2,
    "fight": 0.25,
}

INCIDENT_CLASSES = ("dtp", "road_crack", "road_damage", "fire", "smoke", "fight", "camera_obstructed")

_FINETUNE_WEIGHT_FILES = ("dtp.pt", "dtp_effects.pt", "road_crack.pt", "fight.pt")
# класс события из PDF → файлы в models/ (скачанные HF-веса)
_EVENT_WEIGHT_FILES: dict[str, tuple[str, ...]] = {
    "dtp": ("dtp.pt",),
    "fire": ("dtp_effects.pt",),
    "smoke": ("dtp_effects.pt",),
    "road_crack": ("road_crack.pt",),
    "road_damage": ("road_crack.pt",),
    "fight": ("fight.pt",),
}
_FT_MODELS: dict[str, object] = {}

# для оверлея плеера — не hazard, но полезный контекст
CONTEXT_LABELS = {
    "vehicle": "Транспорт",
}


def _weight_file_ok(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 1_000_000


def list_finetune_weights() -> list[Path]:
    """Все доступные fine-tune веса (ДТП, эффекты, трещины)."""
    out: list[Path] = []
    for name in _FINETUNE_WEIGHT_FILES:
        pt = ROOT / "models" / name
        if _weight_file_ok(pt):
            out.append(pt)
    return out


def weights_for_event(event_class: str | None) -> list[Path]:
    """HF-веса под класс события запроса. Пусто → анализ недоступен."""
    if not event_class:
        return []
    names = _EVENT_WEIGHT_FILES.get(str(event_class).strip().lower()) or ()
    return [ROOT / "models" / name for name in names if _weight_file_ok(ROOT / "models" / name)]


def get_finetune_model(path: Path | str):
    """Кэш YOLO fine-tune — без повторной загрузки на каждый кадр."""
    from ultralytics import YOLO

    p = Path(path)
    key = str(p.resolve())
    model = _FT_MODELS.get(key)
    if model is None:
        model = YOLO(str(p))
        _FT_MODELS[key] = model
    return model


def prefer_finetune_weights() -> Path | None:
    """Первый доступный fine-tune (legacy). Для детекта лучше list_finetune_weights()."""
    found = list_finetune_weights()
    return found[0] if found else None


def _as_weight_paths(weights: Path | str | list[Path | str] | None) -> list[Path]:
    """None → все models/*.pt; один путь → только он; список → существующие файлы."""
    if weights is None:
        return list_finetune_weights()
    if isinstance(weights, (list, tuple)):
        return [Path(w) for w in weights if Path(w).is_file()]
    p = Path(weights)
    return [p] if p.is_file() else []


def _min_conf_for(cls: str | None, threshold: float) -> float:
    need = CLASS_MIN_CONF.get(cls or "", 0.0)
    return max(float(threshold), float(need))


def findings_from_labels(labels, *, threshold=0.6, fps=1.0):
    findings = []
    for label in sorted(labels, key=lambda x: x["time_seconds"]):
        if score(label["confidence"]) < threshold:
            continue
        t = float(label["time_seconds"])
        frame_index = round(t * fps)
        findings.append({
            "time_seconds": round(frame_index / fps, 3) if fps else round(t, 3),
            "frame_index": frame_index,
            "class": canonical(label["class"]),
            "label_ru": CLASSES[canonical(label["class"])],
            "confidence": score(label["confidence"]),
            "bbox": label.get("bbox"),
        })
    return findings


def analyze_fixture_only(fixture, *, threshold=0.6, camera_id=None, address=None):
    """Demo/API path: labeled detections without opening a video file."""
    score(threshold)
    labels = load_fixture(fixture)
    findings = findings_from_labels(labels, threshold=threshold, fps=1.0)
    counts = {name: sum(item["class"] == name for item in findings) for name in CLASSES}
    return {
        "video": None,
        "source": "fixture",
        "camera_id": camera_id,
        "address": address,
        "fps": None,
        "duration_seconds": None,
        "frames_checked": len(labels),
        "threshold": threshold,
        "detections": findings,
        "counts": counts,
    }


def analyze_image(
    image_path,
    *,
    weights=None,
    threshold=0.35,
    camera_id=None,
    address=None,
    backend: str | None = None,
    skip_obstruction: bool = False,
):
    """Detect hazards on one image.

    backend:
      - world (default): YOLO-World open-vocab — no labels / no fine-tune needed
      - finetune: custom city_hazards.pt (only classes it was trained on)
    skip_obstruction: для массового прогона — не плодить «камера закрыта» на тёмных кадрах
    """
    score(threshold)
    image_path = Path(image_path)
    if not image_path.is_file():
        raise ValueError(f"Изображение не найдено: {image_path}")
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Установите зависимости: pip install -r requirements.txt") from exc

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {image_path}")

    mode = (backend or "world").strip().lower()
    model = None
    weight_paths: list[Path] = []
    if mode in ("off", "none", "heuristic"):
        # нет YOLO: не подставляем синтетический open_manhole.pt (фейковые люки)
        source = "heuristic"
        used = "none"
    elif mode == "finetune":
        # None / список → все models/dtp.pt + road_crack.pt; один Path → только он
        weight_paths = _as_weight_paths(weights)
        if not weight_paths:
            raise ValueError("Веса модели не найдены (ожидались models/dtp.pt или road_crack.pt)")
        for wp in weight_paths:
            if not wp.is_file():
                raise ValueError(f"Веса модели не найдены: {wp}")
        source = "yolo"
        used = ",".join(str(p) for p in weight_paths)
    else:
        model = get_world_model(weights)
        source = "yolo_world"
        used = "yolov8s-worldv2.pt"

    findings = []
    if not skip_obstruction:
        blocked = detect_camera_obstruction(image)
        if blocked and blocked["confidence"] >= min(threshold, 0.5):
            findings.append({
                "time_seconds": 0.0,
                "frame_index": 0,
                "label_ru": CLASSES["camera_obstructed"],
                "frame_path": str(image_path).replace("\\", "/"),
                **blocked,
            })

    if mode == "finetune":
        for wp in weight_paths:
            model = get_finetune_model(wp)
            if not any(canonical(name) for _, name in model_names(model)):
                continue
            for detection in detect_yolo(model, image):
                cls = detection["class"]
                if detection["confidence"] >= _min_conf_for(cls, threshold):
                    findings.append({
                        "time_seconds": 0.0,
                        "frame_index": 0,
                        "class": cls,
                        "confidence": detection["confidence"],
                        "bbox": detection["bbox"],
                        "label_ru": detection.get("label_ru") or CLASSES.get(cls, cls),
                        "frame_path": str(image_path).replace("\\", "/"),
                    })
    elif model is not None:
        for detection in detect_yolo(model, image):
            cls = detection["class"]
            if detection["confidence"] >= _min_conf_for(cls, threshold):
                findings.append({
                    "time_seconds": 0.0,
                    "frame_index": 0,
                    "class": cls,
                    "confidence": detection["confidence"],
                    "bbox": detection["bbox"],
                    "label_ru": CLASSES.get(cls, cls),
                    "frame_path": str(image_path).replace("\\", "/"),
                })
    counts = {name: sum(item["class"] == name for item in findings) for name in CLASSES}
    return {
        "image": str(image_path),
        "source": source,
        "weights": used,
        "camera_id": camera_id,
        "address": address,
        "frames_checked": 1,
        "threshold": threshold,
        "detections": findings,
        "counts": counts,
    }


def analyze_bgr(
    image,
    *,
    threshold: float = 0.2,
    weights: Path | str | list[Path | str] | None = None,
    skip_obstruction: bool = True,
    include_context: bool = False,
) -> dict:
    """Детект по BGR-кадру (realtime overlay). По умолчанию только инциденты, без ТС."""
    import numpy as np

    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("пустой кадр")
    h, w = image.shape[:2]
    weight_paths = _as_weight_paths(weights)
    if not weight_paths:
        raise ValueError("Веса модели не найдены (models/dtp.pt …)")

    findings: list[dict] = []
    if not skip_obstruction:
        blocked = detect_camera_obstruction(image)
        if blocked and blocked["confidence"] >= min(threshold, 0.5):
            findings.append({
                "time_seconds": 0.0,
                "frame_index": 0,
                "label_ru": CLASSES["camera_obstructed"],
                **blocked,
            })

    used: list[str] = []
    for wp in weight_paths:
        model = get_finetune_model(wp)
        used.append(str(wp))
        for detection in detect_yolo(model, image, conf=0.05, include_context=include_context):
            cls = detection["class"]
            need = threshold if cls in CONTEXT_LABELS else _min_conf_for(cls, threshold)
            if detection["confidence"] < need:
                continue
            findings.append({
                "time_seconds": 0.0,
                "frame_index": 0,
                "label_ru": detection.get("label_ru") or CLASSES.get(cls, cls),
                "class": cls,
                "confidence": detection["confidence"],
                "bbox": detection["bbox"],
            })

    counts: dict[str, int] = {}
    for item in findings:
        counts[item["class"]] = counts.get(item["class"], 0) + 1
    return {
        "source": "yolo",
        "weights": ",".join(used),
        "width": int(w),
        "height": int(h),
        "threshold": threshold,
        "detections": findings,
        "counts": counts,
    }


def _draw_dets_bgr(frame, detections: list[dict]) -> None:
    """Прожиг боксов инцидентов на кадре (BGR)."""
    import cv2

    colors = {
        "dtp": (59, 104, 218),  # #DA683B «След»
        "road_crack": (138, 204, 61),
        "road_damage": (0, 161, 230),
        "fire": (0, 90, 255),
        "smoke": (180, 180, 180),
        "fight": (200, 80, 200),
    }
    h, w = frame.shape[:2]
    for d in detections:
        b = d.get("bbox")
        if not b or len(b) < 4:
            continue
        # fight-модель часто мажет на весь кадр — такие рамки не рисуем
        if d.get("class") == "fight" and _bbox_area_frac(b, w, h) >= 0.45:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in b[:4]]
        color = colors.get(d.get("class") or "", (0, 200, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{d.get('label_ru') or d.get('class')} {int(round((d.get('confidence') or 0) * 100))}%"
        tw = max(80, 9 * len(label))
        ty = max(18, y1 - 6)
        cv2.rectangle(frame, (x1, ty - 16), (x1 + tw, ty + 2), color, -1)
        cv2.putText(
            frame, label, (x1 + 4, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 10, 10), 1, cv2.LINE_AA,
        )


def annotate_video_1fps(
    src: Path,
    dst: Path,
    *,
    threshold: float = 0.08,
    weights: Path | str | list[Path | str] | None = None,
    hold_seconds: int = 0,
    timeline_path: Path | None = None,
    on_progress=None,
) -> dict:
    """1 кадр/сек → YOLO (ДТП/трещины). hold_seconds=0 — без «кривых» боксов с прошлых секунд."""
    import cv2

    src = Path(src)
    dst = Path(dst)
    if not src.is_file():
        raise ValueError(f"видео не найдено: {src}")
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError(f"не открыть: {src}")
    fps_src = float(cap.get(cv2.CAP_PROP_FPS) or 10.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
    duration = max(1, int(round(n / max(fps_src, 0.1))))
    dst.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dst), fourcc, 1.0, (w, h))
    last: list[dict] = []
    hold_left = 0
    hits = 0
    timeline: list[dict] = []
    try:
        for sec in range(duration):
            if on_progress is not None:
                try:
                    on_progress(sec, duration)
                except Exception:
                    pass
            cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            report = analyze_bgr(
                frame,
                threshold=threshold,
                weights=weights if weights is not None else (ROOT / "models" / "dtp.pt"),
                skip_obstruction=True,
                include_context=False,
            )
            dets = [
                d for d in (report.get("detections") or [])
                if d.get("class") in INCIDENT_CLASSES
            ]
            # для оверлея — только компактные боксы (люди), без полнокадровой «драки»
            draw_dets = [
                d for d in dets
                if not (d.get("class") == "fight" and _bbox_area_frac(d.get("bbox") or [0, 0, 0, 0], w, h) >= 0.45)
            ]
            if dets:
                last = draw_dets
                hold_left = hold_seconds
                hits += 1
            elif hold_left > 0:
                hold_left -= 1
            else:
                last = []
            timeline.append({
                "t": sec,
                "detections": [
                    {
                        "class": d["class"],
                        "label_ru": d.get("label_ru") or d["class"],
                        "confidence": d["confidence"],
                        "bbox": d["bbox"],
                    }
                    for d in last
                ],
            })
            out = frame.copy()
            if last:
                _draw_dets_bgr(out, last)
                cv2.putText(
                    out, f"t={sec:02d}s  ИИ: инцидент", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (89, 122, 255), 2, cv2.LINE_AA,
                )
            else:
                cv2.putText(
                    out, f"t={sec:02d}s", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA,
                )
            writer.write(out)
    finally:
        cap.release()
        writer.release()
    # JSON-таймлайн для браузера (исходное видео + ровные боксы как на фото)
    tl_path = timeline_path or dst.with_name(f"tl_{src.stem}.json")
    tl_path.write_text(
        json.dumps({"width": w, "height": h, "fps": 1, "seconds": timeline}, ensure_ascii=False),
        encoding="utf-8",
    )
    # лучший кадр ситуации — JPEG с прожитой рамкой (вкладка «Фото»)
    best_t, best_conf, best_dets, best_kind = -1, -1.0, [], "ДТП"
    for row in timeline:
        for d in row["detections"]:
            cls = d.get("class") or ""
            if cls not in INCIDENT_CLASSES:
                continue
            if float(d.get("confidence") or 0) > best_conf:
                best_conf = float(d["confidence"])
                best_t = int(row["t"])
                best_dets = row["detections"]
                best_kind = CLASSES.get(cls) or cls
    snap_url = None
    if best_t >= 0:
        cap2 = cv2.VideoCapture(str(src))
        cap2.set(cv2.CAP_PROP_POS_MSEC, best_t * 1000.0)
        ok, frame = cap2.read()
        cap2.release()
        if ok and frame is not None:
            snap = frame.copy()
            _draw_dets_bgr(snap, best_dets)
            cv2.putText(
                snap, f"Ситуация · {best_t}с · {best_kind} {int(best_conf * 100)}%",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (89, 122, 255), 2, cv2.LINE_AA,
            )
            snap_path = tl_path.with_name(f"snap_{tl_path.stem.replace('tl_', '', 1)}.jpg")
            cv2.imwrite(str(snap_path), snap, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            snap_url = f"/fixtures/videos/annotated/{snap_path.name}"
            tl_data = json.loads(tl_path.read_text(encoding="utf-8"))
            tl_data["best_t"] = best_t
            tl_data["best_confidence"] = best_conf
            tl_data["snapshot_url"] = snap_url
            tl_path.write_text(json.dumps(tl_data, ensure_ascii=False), encoding="utf-8")

    return {
        "source": str(src).replace("\\", "/"),
        "annotated": str(dst).replace("\\", "/"),
        "timeline": str(tl_path).replace("\\", "/"),
        "timeline_url": f"/fixtures/videos/annotated/{tl_path.name}",
        "snapshot_url": snap_url,
        "best_t": best_t,
        "seconds": duration,
        "hits": hits,
        "fps": 1.0,
        "width": w,
        "height": h,
    }


def _is_blank_frame(path: Path) -> bool:
    """Чёрный/битый jpeg — не для прогона (ложное «камера закрыта»)."""
    try:
        import cv2
    except ImportError:
        return False
    # 1/8 разрешение — быстрее и меньше RAM, чем полный decode
    flag = getattr(cv2, "IMREAD_REDUCED_GRAYSCALE_8", cv2.IMREAD_GRAYSCALE)
    img = cv2.imread(str(path), flag)
    if img is None or img.size == 0:
        return True
    return float(img.mean()) < 1.0


def sample_dataset_images(
    class_names: tuple[str, ...] | list[str],
    *,
    limit: int = 500,
    seed: int | None = 42,
    datasets_root: Path | None = None,
    prefer_raw: bool = False,
    skip_blank: bool = True,
) -> list[Path]:
    """Pick up to `limit` images. prefer_raw → _raw, добор из train/val.

    Не читает все файлы подряд: shuffle → blank-check с early-stop.
    """
    root = Path(datasets_root) if datasets_root else ROOT / "datasets"
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    n = max(0, int(limit))

    def collect(subs: tuple[str, ...]) -> list[Path]:
        found: list[Path] = []
        for cls in class_names:
            base = root / cls
            if not base.is_dir():
                continue
            for sub in subs:
                folder = base / sub
                if not folder.is_dir():
                    continue
                with os.scandir(folder) as it:
                    for entry in it:
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        name = entry.name
                        dot = name.rfind(".")
                        if dot < 0:
                            continue
                        if name[dot:].lower() in exts:
                            found.append(Path(entry.path))
        return found

    def _is_synth_overlay(name: str) -> bool:
        # train/val pos_* / extra30_* — это нарисованные люки, не уличные кадры
        low = name.lower()
        return low.startswith("pos_") or low.startswith("extra30_")

    labeled = ("train/images", "val/images", "images")
    if prefer_raw:
        # только _raw: иначе в прогон попадают train-кадры с уже нарисованным люком
        pool = collect(("_raw",))
        if not pool:
            pool = [p for p in collect(labeled) if not _is_synth_overlay(p.name)]
    else:
        pool = [p for p in collect(labeled) if not _is_synth_overlay(p.name)]
    if not pool or n == 0:
        return []

    uniq: dict[str, Path] = {}
    for path in pool:
        key = f"{path.parent.parent.name}:{path.name}"
        if path.parent.name == "_raw":
            key = f"_raw:{path.name}"
        uniq.setdefault(key, path)
    pool = list(uniq.values())
    rng = random.Random(seed)
    rng.shuffle(pool)
    # не гоняем blank-check по тысячам кадров — хватит небольшого пула
    if skip_blank and len(pool) > n * 3:
        pool = pool[: n * 3]
    if not skip_blank:
        return pool[:n]
    out: list[Path] = []
    for path in pool:
        if not _is_blank_frame(path):
            out.append(path)
            if len(out) >= n:
                break
    return out


def analyze(video, *, weights=None, fixture=None, interval=1.0, threshold=0.6,
            camera_id=None, address=None):
    if (weights is None) == (fixture is None):
        raise ValueError("Выберите ровно один режим: --weights или --fixture")
    if video is None:
        if fixture is None:
            raise ValueError("Без видео нужен --fixture")
        return analyze_fixture_only(fixture, threshold=threshold,
                                    camera_id=camera_id, address=address)
    if not video.is_file():
        raise ValueError(f"Видеофайл не найден: {video}")
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("--interval должен быть больше нуля")
    score(threshold)

    labels = load_fixture(fixture) if fixture is not None else None
    model = None
    if weights is not None:
        if not weights.is_file():
            raise ValueError(f"Веса модели не найдены: {weights}")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Установите зависимости: pip install -r requirements.txt") from exc
        model = get_finetune_model(weights)
        if not any(canonical(name) for _, name in model_names(model)):
            raise ValueError("Веса YOLO не содержат целевых классов. Нужна модель, обученная на городских проблемах.")

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Установите зависимости: pip install -r requirements.txt") from exc

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Не удалось открыть видео: {video}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Не удалось определить FPS видео")
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        findings = []
        frames_checked = 0
        if labels is not None:
            if not labels:
                ok, _ = capture.read()
                if not ok:
                    raise ValueError("Видео не содержит декодируемых кадров")
                frames_checked = 1
            # Seek to each labeled instant and confirm that the video contains a decodable frame.
            for label in sorted(labels, key=lambda x: x["time_seconds"]):
                frame_index = round(label["time_seconds"] * fps)
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, _ = capture.read()
                if not ok:
                    raise ValueError(f"Нет кадра видео на отметке {label['time_seconds']} с")
                frames_checked += 1
                if score(label["confidence"]) >= threshold:
                    findings.append({
                        "time_seconds": round(frame_index / fps, 3),
                        "frame_index": frame_index,
                        "class": canonical(label["class"]),
                        "label_ru": CLASSES[canonical(label["class"])],
                        "confidence": score(label["confidence"]),
                        "bbox": label.get("bbox"),
                    })
        else:
            step = max(1, round(fps * interval))
            frame_index = 0
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                if frame_index % step == 0:
                    frames_checked += 1
                    for detection in detect_yolo(model, image):
                        if detection["confidence"] >= threshold:
                            findings.append({
                                "time_seconds": round(frame_index / fps, 3),
                                "frame_index": frame_index,
                                "label_ru": CLASSES[detection["class"]],
                                **detection,
                            })
                frame_index += 1
            if frame_index == 0:
                raise ValueError("Видео не содержит декодируемых кадров")
        counts = {name: sum(item["class"] == name for item in findings) for name in CLASSES}
        return {
            "video": str(video),
            "source": "fixture" if labels is not None else "yolo",
            "camera_id": camera_id,
            "address": address,
            "fps": round(fps, 3),
            "duration_seconds": round(total_frames / fps, 3) if total_frames > 0 else None,
            "frames_checked": frames_checked,
            "threshold": threshold,
            "detections": findings,
            "counts": counts,
        }
    finally:
        capture.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Детекция городских проблем на видео → JSON")
    parser.add_argument("video", type=Path, nargs="?", default=None,
                        help="Путь к видеофайлу (не нужен с --fixture-only)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", type=Path, help="Свои веса YOLO с целевыми классами (.pt)")
    source.add_argument("--fixture", type=Path, help="Предварительно размеченные находки (.json), без инференса")
    parser.add_argument("--fixture-only", action="store_true",
                        help="Только fixture, без открытия видео (для API/Docker-демо)")
    parser.add_argument("--output", type=Path, help="Файл результата (по умолчанию stdout)")
    parser.add_argument("--interval", type=float, default=1.0, help="Интервал анализа кадров в секундах (YOLO)")
    parser.add_argument("--threshold", type=float, default=0.6, help="Минимальная уверенность 0..1")
    parser.add_argument("--camera-id")
    parser.add_argument("--address")
    args = parser.parse_args(argv)
    try:
        if args.fixture_only:
            if args.fixture is None:
                raise ValueError("--fixture-only требует --fixture")
            result = analyze_fixture_only(args.fixture, threshold=args.threshold,
                                          camera_id=args.camera_id, address=args.address)
        else:
            if args.video is None:
                raise ValueError("Укажите video или --fixture-only")
            result = analyze(args.video, weights=args.weights, fixture=args.fixture,
                             interval=args.interval, threshold=args.threshold,
                             camera_id=args.camera_id, address=args.address)
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
    except (ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
