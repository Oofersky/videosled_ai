"""Generate short synthetic demo MP4 clips (not real CCTV)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "fixtures" / "videos"


def _clip(path: Path, title: str, color: tuple[int, int, int], n: int = 48) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 640, 360
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 8.0, (w, h))
    for i in range(n):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:] = color
        # moving "car" blob — clearly synthetic
        x = int(40 + (w - 120) * (i / max(n - 1, 1)))
        cv2.rectangle(frame, (x, h // 2 - 20), (x + 70, h // 2 + 20), (240, 240, 240), -1)
        cv2.putText(
            frame,
            "DEMO / NOT REAL CCTV",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            title[:40],
            (16, 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 240, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"t={i/8:.1f}s",
            (16, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 220, 230),
            1,
            cv2.LINE_AA,
        )
        writer.write(frame)
    writer.release()


def main() -> None:
    clips = [
        ("lenina8_1430.mp4", "KGD-LEN-08 14:30-15:15", (28, 52, 78)),
        ("lenina8_1500.mp4", "KGD-LEN-08 15:00-16:00", (32, 60, 70)),
        ("lenina10_1430.mp4", "KGD-LEN-10 14:30-15:30", (40, 48, 72)),
        ("mira_1000.mp4", "KGD-MIR-01 10:00-11:00", (36, 64, 58)),
        ("bagration_1400.mp4", "KGD-BAG-12 14:00-16:00", (55, 40, 48)),
        ("pobedy_day.mp4", "KGD-POV-01 day archive", (30, 45, 80)),
        ("sovetsky_1400.mp4", "KGD-SOV-22 14:00-15:30", (45, 50, 40)),
        ("chern_1200.mp4", "KGD-CHR-05 demo", (50, 42, 60)),
    ]
    for name, title, color in clips:
        _clip(OUT / name, title, color)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
