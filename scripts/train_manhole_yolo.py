"""Fine-tune YOLO on a single-class hazard dataset → models/city_hazards.pt"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _class_from_yaml(src: Path) -> str:
    text = src.read_text(encoding="utf-8")
    m = re.search(r"^\s*0:\s*([A-Za-z0-9_]+)\s*$", text, re.M)
    return m.group(1) if m else src.parent.name


def _runtime_data_yaml(src: Path, class_name: str) -> Path:
    """Ultralytics resolves path:. against cwd — pin absolute dataset root."""
    root = src.resolve().parent
    train = root / "train" / "images"
    val = root / "val" / "images"
    if not train.is_dir() or not val.is_dir():
        raise SystemExit(f"dataset images missing under {root} (train/val/images)")
    out = root / "data.runtime.yaml"
    out.write_text(
        "\n".join(
            [
                f"path: {root.as_posix()}",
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "datasets" / "dtp" / "data.yaml")
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--class-name", default="")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "dtp.pt")
    ap.add_argument("--run-name", default="")
    ap.add_argument("--mosaic", type=float, default=1.0)
    ap.add_argument("--mixup", type=float, default=0.1)
    ap.add_argument("--close-mosaic", type=int, default=10)
    ap.add_argument("--freeze", type=int, default=0)
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--resume", action="store_true", help="continue from checkpoint with optimizer state")
    args = ap.parse_args()


    if not args.data.is_file():
        raise SystemExit(f"dataset missing: {args.data}")

    class_name = args.class_name or _class_from_yaml(args.data)
    data_yaml = _runtime_data_yaml(args.data, class_name)

    import torch
    from ultralytics import YOLO

    if args.device == "auto":
        args.device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Training device: {'CUDA:0' if args.device == '0' else args.device}")

    if args.epochs < 1 or args.epochs > 300:
        raise SystemExit("--epochs must be between 1 and 300")
    if args.imgsz < 32 or args.batch < 1:
        raise SystemExit("--imgsz must be >= 32 and --batch must be >= 1")

    run_name = args.run_name or class_name
    run_dir = ROOT / "runs" / class_name / run_name
    model = YOLO(args.model)
    train_args = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "cache": "ram",
        "project": str(run_dir.parent),
        "name": run_dir.name,
        "exist_ok": True,
        "pretrained": True,
        "patience": 12,
        "verbose": True,
        "workers": 0,
        "cos_lr": True,
        # road-damage / Ultralytics defaults: mosaic on, close last N epochs
        "mosaic": float(args.mosaic),
        "mixup": float(args.mixup),
        "copy_paste": 0.0,
        "close_mosaic": int(args.close_mosaic),
        "freeze": int(args.freeze),
        "lr0": float(args.lr0),
    }
    if args.resume:
        results = model.train(resume=True, device=args.device)
    else:
        results = model.train(**train_args)
    best = Path(results.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        best = Path(results.save_dir) / "weights" / "last.pt"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, args.out)
    print("saved", args.out.resolve())

    smoke = ROOT / "fixtures" / "frames" / "demo_frame.jpeg"
    if smoke.is_file():
        pred = YOLO(str(args.out))
        out = pred.predict(str(smoke), conf=0.25, verbose=False)
        n = len(out[0].boxes) if out and out[0].boxes is not None else 0
        print(f"smoke detections on demo_frame: {n}")


if __name__ == "__main__":
    main()
