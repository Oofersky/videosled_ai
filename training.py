"""Training job tracker for per-class YOLO fine-tune.

simulated — UI demo ticks. yolo — real Ultralytics with live progress from results.csv.
"""

from __future__ import annotations

import csv
import json
import queue
import subprocess
import sys
import threading
import time
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
STORE_PATH = ROOT / "data" / "training" / "jobs.json"
MODELS_REGISTRY = ROOT / "data" / "training" / "models.json"
STATUSES = ("queued", "running", "completed", "failed", "cancelled")
TRAINABLE_CLASSES = (
    "open_manhole",
    "dtp",
    "fire",
    "smoke",
    "fight",
    "suspicious_object",
    "abandoned_object",
    "flooding",
    "overflow_bin",
    "road_damage",
    "road_crack",
)
# Только эти два класса в UI: архив zip ↔ HF-веса ↔ datasets/<class>.
UI_TRAIN_CLASSES = ("dtp", "road_crack")
CLASS_LABEL_RU = {
    "dtp": "ДТП",
    "road_crack": "Трещина асфальта",
}

# Дообучение HF на локальных zip. Параметры сам подставляет start_auto().
CLASS_PRESETS: dict[str, dict[str, Any]] = {
    "dtp": {
        "base_model": "models/dtp.hf.pt",
        "epochs": 15,
        "imgsz": 640,
        "batch": 2,
        "mode": "yolo",
        "mosaic": 1.0,
        "mixup": 0.05,
        "close_mosaic": 5,
        "freeze": 10,
        "lr0": 0.005,
        "why": "HF YOLO11 accident (MIT) ← avariya_dt.zip",
        "zip_source": "avariya_dt.zip",
        "zip_clips": 80,
    },
    "road_crack": {
        "base_model": "models/road_crack.hf.pt",
        "epochs": 20,
        "imgsz": 640,
        "batch": 4,
        "mode": "yolo",
        "mosaic": 1.0,
        "mixup": 0.05,
        "close_mosaic": 5,
        "freeze": 10,
        "lr0": 0.005,
        "why": "HF RDD YOLOv8s ← cracks_road.zip",
        "zip_source": "cracks_road.zip",
        "zip_n_train": 250,
        "zip_n_val": 50,
    },
}


def discover_targets() -> list[dict[str, Any]]:
    """Авто: класс → zip + HF-база + датасет + готовность к дообучению."""
    rows: list[dict[str, Any]] = []
    for cls in UI_TRAIN_CLASSES:
        p = CLASS_PRESETS[cls]
        zip_name = str(p.get("zip_source") or "")
        base = str(p.get("base_model") or "")
        zip_path = ROOT / zip_name if zip_name else None
        base_path = ROOT / base if base.startswith("models/") else None
        data_yaml = ROOT / "datasets" / cls / "data.yaml"
        out_w = ROOT / "models" / f"{cls}.pt"
        zip_ok = bool(zip_path and zip_path.is_file())
        base_ok = bool(base_path and base_path.is_file())
        rows.append(
            {
                "class_name": cls,
                "label_ru": CLASS_LABEL_RU.get(cls, cls),
                "zip": zip_name,
                "zip_ready": zip_ok,
                "base_model": base,
                "base_ready": base_ok,
                "dataset_ready": data_yaml.is_file(),
                "weights_out": f"models/{cls}.pt",
                "weights_ready": out_w.is_file() and out_w.stat().st_size > 1_000_000,
                "epochs": int(p.get("epochs") or 15),
                "batch": int(p.get("batch") or 4),
                "why": p.get("why") or "",
                "can_train": zip_ok and base_ok,
            }
        )
    return rows


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _empty_store() -> dict[str, Any]:
    return {"jobs": [], "active_job_id": None}


def _read_models() -> list[dict[str, Any]]:
    try:
        data = json.loads(MODELS_REGISTRY.read_text(encoding="utf-8"))
        return list(data.get("models") or [])
    except (OSError, json.JSONDecodeError, AttributeError):
        return []


def _write_models(models: list[dict[str, Any]]) -> None:
    MODELS_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    tmp = MODELS_REGISTRY.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({"models": models}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tmp.replace(MODELS_REGISTRY)


def register_trained_model(
    *,
    class_name: str,
    weights_path: str,
    map50: float | None,
    map50_95: float | None = None,
    epochs: int | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Upsert one entry in the trained-models list (accuracy as percent)."""
    acc = None if map50 is None else round(float(map50) * 100, 1)
    entry = {
        "class_name": class_name,
        "label_ru": {
            "open_manhole": "открытый люк",
            "dtp": "ДТП",
            "fire": "пожар",
            "smoke": "дым",
            "fight": "потасовка",
            "suspicious_object": "подозрительный предмет",
            "abandoned_object": "брошенный предмет",
            "flooding": "затопление",
            "overflow_bin": "переполненный контейнер",
            "road_damage": "повреждение дороги",
        }.get(class_name, class_name),
        "weights_path": weights_path,
        "accuracy_pct": acc,
        "map50": map50,
        "map50_95": map50_95,
        "epochs": epochs,
        "job_id": job_id,
        "updated_at": _now(),
    }
    models = [m for m in _read_models() if m.get("class_name") != class_name]
    models.append(entry)
    models.sort(key=lambda m: m.get("updated_at") or "", reverse=True)
    _write_models(models)
    return entry


def list_trained_models() -> list[dict[str, Any]]:
    models = _read_models()
    # seed from disk if registry empty but dtp weights exist
    if not models:
        path = ROOT / "models" / "dtp.pt"
        if path.is_file():
            register_trained_model(
                class_name="dtp",
                weights_path="models/dtp.pt",
                map50=None,
                epochs=0,
            )
            models = _read_models()
    # люк больше не показываем в реестре
    return [m for m in models if m.get("class_name") != "open_manhole"]


class TrainingTracker:
    def __init__(self, path: Path = STORE_PATH):
        self.path = path
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[str] | None = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write(_empty_store())
        self._fail_orphans_after_restart()

    def _fail_orphans_after_restart(self) -> None:
        """After uvicorn restart the worker is gone — don't leave ghost queued/running."""
        with self._lock:
            data = self._read()
            changed = False
            for job in data.get("jobs") or []:
                if job.get("status") in ("queued", "running"):
                    job["status"] = "failed"
                    job["finished_at"] = _now()
                    job["log"] = (job.get("log") or [])[-80:]
                    job["log"].append(
                        f"{_now()} failed · процесс оборван (рестарт сервиса). Запустите снова."
                    )
                    changed = True
            if changed:
                data["active_job_id"] = None
                self._write(data)

    def _read(self) -> dict[str, Any]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return _empty_store()

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = self._read().get("jobs") or []
            return sorted(jobs, key=lambda j: j.get("created_at") or "", reverse=True)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            for job in self._read().get("jobs") or []:
                if job.get("id") == job_id:
                    return deepcopy(job)
        return None

    def active(self) -> dict[str, Any] | None:
        with self._lock:
            data = self._read()
            active_id = data.get("active_job_id")
            if not active_id:
                return None
            for job in data.get("jobs") or []:
                if job.get("id") == active_id:
                    return deepcopy(job)
        return None

    def start_auto(self, class_name: str, *, device: str = "auto") -> dict[str, Any]:
        """Один клик: класс → пресет (HF + zip + эпохи) без ручных полей."""
        if class_name not in CLASS_PRESETS:
            raise ValueError(f"нет пресета для {class_name}")
        p = CLASS_PRESETS[class_name]
        target = next((t for t in discover_targets() if t["class_name"] == class_name), None)
        if target and not target.get("base_ready"):
            raise ValueError(f"нет HF-базы {p.get('base_model')} — см. models/SOURCES.md")
        if target and not target.get("zip_ready") and not (ROOT / "datasets" / class_name / "data.yaml").is_file():
            raise ValueError(f"нет архива {p.get('zip_source')} и нет datasets/{class_name}")
        return self.start(
            base_model=str(p["base_model"]),
            epochs=int(p["epochs"]),
            imgsz=int(p["imgsz"]),
            batch=int(p["batch"]),
            class_name=class_name,
            device=device,
            mode="yolo",
        )

    def start(
        self,
        *,
        base_model: str = "models/dtp.hf.pt",
        epochs: int = 15,
        imgsz: int = 640,
        class_name: str = "dtp",
        batch: int = 2,
        device: str = "auto",
        mode: str = "yolo",
    ) -> dict[str, Any]:
        if epochs < 1 or epochs > 300:
            raise ValueError("epochs: 1..300")
        if imgsz not in (320, 416, 512, 640, 1280):
            raise ValueError("imgsz: 320|416|512|640|1280")
        if mode not in ("simulated", "yolo"):
            raise ValueError("mode: simulated|yolo")
        if device not in ("auto", "cpu", "0"):
            raise ValueError("device: auto|cpu|0")
        if class_name not in UI_TRAIN_CLASSES:
            raise ValueError(
                f"класс недоступен: {class_name}. Доступно: {'|'.join(UI_TRAIN_CLASSES)}"
            )
        data_yaml = ROOT / "datasets" / class_name / "data.yaml"
        preset = CLASS_PRESETS.get(class_name) or {}
        zip_name = preset.get("zip_source")
        # zip соберёт датасет в _run_yolo — data.yaml может появиться позже
        if mode == "yolo" and not data_yaml.is_file() and not (zip_name and (ROOT / str(zip_name)).is_file()):
            raise ValueError(f"нет datasets/{class_name}/data.yaml и нет архива {zip_name}")

        with self._lock:
            data = self._read()
            active_id = data.get("active_job_id")
            if active_id:
                for job in data.get("jobs") or []:
                    if job.get("id") == active_id and job.get("status") in ("queued", "running"):
                        raise ValueError("Уже есть активный прогон — дождитесь или отмените")

            job = {
                "id": f"train-{uuid.uuid4().hex[:8]}",
                "status": "queued",
                "mode": mode,
                "created_at": _now(),
                "started_at": None,
                "finished_at": None,
                "config": {
                    "base_model": base_model or preset.get("base_model") or "models/dtp.hf.pt",
                    "epochs": int(epochs),
                    "imgsz": int(imgsz),
                    "batch": int(batch),
                    "class_name": class_name,
                    "optimizer": "AdamW",
                    "device": device,
                    "mosaic": preset.get("mosaic"),
                    "mixup": preset.get("mixup"),
                    "close_mosaic": preset.get("close_mosaic"),
                    "freeze": preset.get("freeze"),
                    "lr0": preset.get("lr0"),
                    "zip_source": preset.get("zip_source"),
                    "zip_clips": preset.get("zip_clips"),
                    "zip_n_train": preset.get("zip_n_train"),
                    "zip_n_val": preset.get("zip_n_val"),
                },
                "progress": {
                    "epoch": 0,
                    "epochs": int(epochs),
                    "percent": 0.0,
                    "box_loss": None,
                    "cls_loss": None,
                    "dfl_loss": None,
                    "map50": None,
                    "map50_95": None,
                    "lr": 0.001,
                    "eta_seconds": None,
                },
                "metrics_history": [],
                "log": [f"{_now()} queued · дообучение · {CLASS_LABEL_RU.get(class_name, class_name)}"],
                "weights_path": None,
                "note": f"HF + {preset.get('zip_source') or 'датасет'} → models/{class_name}.pt",
            }
            data.setdefault("jobs", []).append(job)
            data["active_job_id"] = job["id"]
            self._write(data)

        self._ensure_worker()
        return deepcopy(job)

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            data = self._read()
            for job in data.get("jobs") or []:
                if job.get("id") != job_id:
                    continue
                if job.get("status") not in ("queued", "running"):
                    raise ValueError("Отменить можно только queued/running")
                job["status"] = "cancelled"
                job["finished_at"] = _now()
                job["log"].append(f"{_now()} cancelled")
                if data.get("active_job_id") == job_id:
                    data["active_job_id"] = None
                self._write(data)
                self._stop.set()
                proc = self._proc
                if proc and proc.poll() is None:
                    proc.kill()
                return deepcopy(job)
        raise KeyError(job_id)

    def _ensure_worker(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, name="train-tracker", daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while not self._stop.is_set():
            job = self.active()
            if not job or job.get("status") not in ("queued", "running"):
                return
            if job.get("mode") == "simulated":
                self._tick_simulated(job["id"])
                time.sleep(0.7)
            else:
                self._run_yolo(job["id"])
                return

    def _append_log(self, job_id: str, line: str) -> None:
        with self._lock:
            data = self._read()
            for job in data.get("jobs") or []:
                if job.get("id") != job_id:
                    continue
                job.setdefault("log", []).append(line)
                job["log"] = job["log"][-120:]
                self._write(data)
                return

    def _sync_results_csv(
        self, job_id: str, epochs_total: int, class_name: str, results_csv: Path | None = None
    ) -> None:
        if results_csv is None:
            results_csv = ROOT / "runs" / class_name / "results.csv"
        if not results_csv.is_file():
            return
        try:
            with results_csv.open(encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
        except (OSError, csv.Error):
            return
        if not rows:
            return
        last = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in rows[-1].items()}

        def num(*keys: str) -> float | None:
            for k in keys:
                raw = last.get(k)
                if raw in (None, ""):
                    continue
                try:
                    return float(raw)
                except ValueError:
                    continue
            return None

        epoch = int(num("epoch") or 0) + 1
        box = num("train/box_loss")
        cls = num("train/cls_loss")
        dfl = num("train/dfl_loss")
        map50 = num("metrics/mAP50(B)", "metrics/mAP50")
        map5095 = num("metrics/mAP50-95(B)", "metrics/mAP50-95")
        if epoch <= 0:
            return

        with self._lock:
            data = self._read()
            for job in data.get("jobs") or []:
                if job.get("id") != job_id:
                    continue
                prog = job["progress"]
                if int(prog.get("epoch") or 0) == epoch and map50 is not None and prog.get("map50") == map50:
                    return
                prog.update(
                    {
                        "epoch": epoch,
                        "epochs": epochs_total,
                        "percent": round(100 * epoch / max(epochs_total, 1), 1),
                        "box_loss": box,
                        "cls_loss": cls,
                        "dfl_loss": dfl,
                        "map50": map50,
                        "map50_95": map5095,
                        "eta_seconds": None,
                    }
                )
                hist = job.setdefault("metrics_history", [])
                if not hist or hist[-1].get("epoch") != epoch:
                    hist.append(
                        {
                            "epoch": epoch,
                            "box_loss": box,
                            "cls_loss": cls,
                            "map50": map50,
                            "map50_95": map5095,
                        }
                    )
                job["log"].append(
                    f"{_now()} epoch {epoch}/{epochs_total} · box={box} mAP50={map50}"
                )
                job["log"] = job["log"][-120:]
                self._write(data)
                return

    def _ensure_dtp_from_zip(self, job_id: str, cfg: dict[str, Any]) -> None:
        """Stream frames from avariya_dt.zip into datasets/dtp (no full unpack)."""
        zip_name = str(cfg.get("zip_source") or CLASS_PRESETS.get("dtp", {}).get("zip_source") or "avariya_dt.zip")
        zip_path = ROOT / zip_name
        out = ROOT / "datasets" / "dtp"
        train_imgs = out / "train" / "images"
        n_exist = len(list(train_imgs.glob("*.jpg"))) + len(list(train_imgs.glob("*.jpeg"))) if train_imgs.is_dir() else 0
        want = int(cfg.get("zip_clips") or CLASS_PRESETS.get("dtp", {}).get("zip_clips") or 80)
        # уже собрано из zip — не пересобирать каждый train
        if n_exist >= max(16, want // 2) and (out / "manifest_zip.json").is_file():
            self._append_log(job_id, f"{_now()} dtp dataset ready · {n_exist} train frames")
            return
        if not zip_path.is_file():
            if n_exist >= 8:
                self._append_log(job_id, f"{_now()} dtp zip missing · using existing {n_exist} frames")
                return
            raise FileNotFoundError(f"нет {zip_path.name} и мало кадров в datasets/dtp")
        self._append_log(job_id, f"{_now()} dtp · стрим {want} клипов из {zip_path.name} (без распаковки)…")
        sys.path.insert(0, str(ROOT / "scripts"))
        from build_dtp_from_zip import build  # noqa: WPS433

        meta = build(zip_path, out, n=want, seed=int(cfg.get("seed") or 42), neighbors=0, prefer_real=0.7)
        self._append_log(job_id, f"{_now()} dtp ready · frames={meta.get('frames')} train={meta.get('train')}")

    def _ensure_cracks_from_zip(self, job_id: str, cfg: dict[str, Any]) -> None:
        """Stream crack labels from cracks_road.zip into datasets/road_crack."""
        preset = CLASS_PRESETS.get("road_crack") or {}
        zip_name = str(cfg.get("zip_source") or preset.get("zip_source") or "cracks_road.zip")
        zip_path = ROOT / zip_name
        out = ROOT / "datasets" / "road_crack"
        train_imgs = out / "train" / "images"
        n_exist = len(list(train_imgs.glob("*.jpg"))) + len(list(train_imgs.glob("*.jpeg"))) + len(list(train_imgs.glob("*.png"))) if train_imgs.is_dir() else 0
        want = int(cfg.get("zip_n_train") or preset.get("zip_n_train") or 400)
        if n_exist >= max(32, want // 2) and (out / "manifest_zip.json").is_file():
            self._append_log(job_id, f"{_now()} road_crack dataset ready · {n_exist} train")
            return
        if not zip_path.is_file():
            if n_exist >= 16:
                self._append_log(job_id, f"{_now()} cracks zip missing · using existing {n_exist}")
                return
            raise FileNotFoundError(f"нет {zip_path.name} и мало кадров в datasets/road_crack")
        n_val = int(cfg.get("zip_n_val") or preset.get("zip_n_val") or 80)
        self._append_log(job_id, f"{_now()} road_crack · стрим {want}+{n_val} из {zip_path.name}…")
        sys.path.insert(0, str(ROOT / "scripts"))
        from build_cracks_from_zip import build  # noqa: WPS433

        meta = build(zip_path, out, n_train=want, n_val=n_val, seed=int(cfg.get("seed") or 42))
        self._append_log(
            job_id,
            f"{_now()} road_crack ready · train={meta.get('train')} val={meta.get('val')}",
        )

    def _run_yolo(self, job_id: str) -> None:
        with self._lock:
            data = self._read()
            job = next((j for j in data.get("jobs") or [] if j.get("id") == job_id), None)
            if not job:
                return
            job["status"] = "running"
            job["started_at"] = _now()
            cfg = job["config"]
            epochs_total = int(cfg.get("epochs") or 30)
            job["log"].append(
                f"{_now()} running · YOLO · device={cfg.get('device', 'auto')} · ждите первую эпоху"
            )
            self._write(data)

        class_name = str(cfg.get("class_name") or "dtp")
        results_csv = ROOT / "runs" / class_name / job_id / "results.csv"
        data_yaml = ROOT / "datasets" / class_name / "data.yaml"
        if class_name == "dtp":
            try:
                self._ensure_dtp_from_zip(job_id, cfg)
            except Exception as exc:  # noqa: BLE001
                self._fail(job_id, f"dtp zip: {exc}")
                return
        elif class_name == "road_crack":
            try:
                self._ensure_cracks_from_zip(job_id, cfg)
            except Exception as exc:  # noqa: BLE001
                self._fail(job_id, f"road_crack zip: {exc}")
                return
        if not data_yaml.is_file():
            self._fail(job_id, f"Нет датасета: {data_yaml}")
            return

        preset = CLASS_PRESETS.get(class_name) or {}
        raw_base = str(cfg.get("base_model") or preset.get("base_model") or "yolov8n.pt")
        start_weights = Path(raw_base)
        if not start_weights.is_file():
            local = ROOT / raw_base
            if local.is_file():
                start_weights = local
        mosaic = float(cfg.get("mosaic") if cfg.get("mosaic") is not None else preset.get("mosaic", 1.0))
        mixup = float(cfg.get("mixup") if cfg.get("mixup") is not None else preset.get("mixup", 0.1))
        close_mosaic = int(
            cfg.get("close_mosaic") if cfg.get("close_mosaic") is not None else preset.get("close_mosaic", 10)
        )
        freeze = int(cfg.get("freeze") if cfg.get("freeze") is not None else preset.get("freeze", 0))
        lr0 = float(cfg.get("lr0") if cfg.get("lr0") is not None else preset.get("lr0", 0.01))
        self._append_log(
            job_id,
            f"{_now()} fine-tune source · {start_weights} · mosaic={mosaic} freeze={freeze}",
        )
        if not start_weights.is_file() and not str(start_weights).endswith((".pt", ".pth")):
            self._fail(job_id, f"нет базовых весов: {raw_base}")
            return
        if raw_base.startswith("models/") and not start_weights.is_file():
            self._fail(job_id, f"нет HF-базы {raw_base} — скачайте по models/SOURCES.md")
            return
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "scripts" / "train_manhole_yolo.py"),
            "--data",
            str(data_yaml),
            "--class-name",
            class_name,
            "--model",
            str(start_weights),
            "--epochs",
            str(epochs_total),
            "--imgsz",
            str(cfg.get("imgsz") or 640),
            "--batch",
            str(cfg.get("batch") or 4),
            "--device",
            "" if cfg.get("device") == "auto" else str(cfg.get("device") or "cpu"),
            "--mosaic",
            str(mosaic),
            "--mixup",
            str(mixup),
            "--close-mosaic",
            str(close_mosaic),
            "--freeze",
            str(freeze),
            "--lr0",
            str(lr0),
            "--out",
            str(ROOT / "models" / f"{class_name}.pt"),
            "--run-name",
            job_id,
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            self._fail(job_id, f"Не удалось запустить train: {exc}")
            return

        proc = self._proc
        assert proc.stdout is not None
        q: queue.Queue[str | None] = queue.Queue()

        def _reader() -> None:
            try:
                for line in proc.stdout:
                    q.put(line.rstrip("\n"))
            finally:
                q.put(None)

        threading.Thread(target=_reader, name="yolo-stdout", daemon=True).start()

        while True:
            if self._stop.is_set():
                if proc.poll() is None:
                    proc.kill()
                self._append_log(job_id, f"{_now()} killed · отмена")
                break
            try:
                while True:
                    line = q.get_nowait()
                    if line is None:
                        break
                    if line.strip():
                        self._append_log(job_id, line[:500])
            except queue.Empty:
                pass
            self._sync_results_csv(job_id, epochs_total, class_name, results_csv)
            if proc.poll() is not None:
                # drain
                while True:
                    try:
                        line = q.get(timeout=0.2)
                    except queue.Empty:
                        break
                    if line is None:
                        break
                    if line and line.strip():
                        self._append_log(job_id, line[:500])
                self._sync_results_csv(job_id, epochs_total, class_name, results_csv)
                break
            time.sleep(1.5)

        code = proc.poll()
        self._proc = None

        with self._lock:
            data = self._read()
            job = next((j for j in data.get("jobs") or [] if j.get("id") == job_id), None)
            if not job:
                return
            if job.get("status") == "cancelled":
                data["active_job_id"] = None
                self._write(data)
                self._stop.set()
                return
            if code not in (0, None):
                job["status"] = "failed"
                job["finished_at"] = _now()
                job["log"].append(f"{_now()} failed · exit {code}")
            elif self._stop.is_set() and code not in (0,):
                job["status"] = "cancelled"
                job["finished_at"] = _now()
            else:
                class_name = str((job.get("config") or {}).get("class_name") or "dtp")
                weights_rel = f"models/{class_name}.pt"
                map50 = (job.get("progress") or {}).get("map50")
                map5095 = (job.get("progress") or {}).get("map50_95")
                register_trained_model(
                    class_name=class_name,
                    weights_path=weights_rel,
                    map50=float(map50) if map50 is not None else None,
                    map50_95=float(map5095) if map5095 is not None else None,
                    epochs=epochs_total,
                    job_id=job_id,
                )
                job["status"] = "completed"
                job["finished_at"] = _now()
                job["weights_path"] = weights_rel
                job["progress"].update(
                    {"epoch": epochs_total, "epochs": epochs_total, "percent": 100.0}
                )
                acc = "—" if map50 is None else f"{round(float(map50) * 100, 1)}%"
                job["log"].append(f"{_now()} completed · {weights_rel} · точность {acc}")
            data["active_job_id"] = None
            self._write(data)
            self._stop.set()

    def _fail(self, job_id: str, message: str) -> None:
        with self._lock:
            data = self._read()
            for job in data.get("jobs") or []:
                if job.get("id") != job_id:
                    continue
                job["status"] = "failed"
                job["finished_at"] = _now()
                job["log"].append(f"{_now()} failed · {message}")
                if data.get("active_job_id") == job_id:
                    data["active_job_id"] = None
                self._write(data)
                return

    def _tick_simulated(self, job_id: str) -> None:
        with self._lock:
            data = self._read()
            job = next((j for j in data.get("jobs") or [] if j.get("id") == job_id), None)
            if not job or job.get("status") == "cancelled":
                return
            if job["status"] == "queued":
                job["status"] = "running"
                job["started_at"] = _now()
                job["log"].append(f"{_now()} running · simulated fine-tune")

            prog = job["progress"]
            epochs = int(job["config"]["epochs"])
            epoch = int(prog.get("epoch") or 0) + 1
            if epoch > epochs:
                return

            t = epoch / epochs
            box = round(1.35 * (1 - 0.72 * t) + 0.08, 4)
            cls = round(1.1 * (1 - 0.68 * t) + 0.05, 4)
            dfl = round(0.95 * (1 - 0.6 * t) + 0.04, 4)
            map50 = round(0.22 + 0.63 * (t**0.85), 4)
            map5095 = round(0.12 + 0.41 * (t**0.9), 4)
            eta = max(0, int((epochs - epoch) * 0.7))

            prog.update(
                {
                    "epoch": epoch,
                    "epochs": epochs,
                    "percent": round(100 * epoch / epochs, 1),
                    "box_loss": box,
                    "cls_loss": cls,
                    "dfl_loss": dfl,
                    "map50": map50,
                    "map50_95": map5095,
                    "lr": round(0.001 * (1 - 0.85 * t) + 1e-5, 6),
                    "eta_seconds": eta,
                }
            )
            job["metrics_history"].append(
                {
                    "epoch": epoch,
                    "box_loss": box,
                    "cls_loss": cls,
                    "map50": map50,
                    "map50_95": map5095,
                }
            )
            job["log"].append(
                f"{_now()} epoch {epoch}/{epochs} · box={box} cls={cls} mAP50={map50}"
            )
            job["log"] = job["log"][-80:]

            if epoch >= epochs:
                job["status"] = "completed"
                job["finished_at"] = _now()
                job["weights_path"] = "models/dtp.pt"
                job["log"].append(
                    f"{_now()} completed · weights → models/dtp.pt (target path)"
                )
                data["active_job_id"] = None
                self._stop.set()

            self._write(data)


tracker = TrainingTracker()
