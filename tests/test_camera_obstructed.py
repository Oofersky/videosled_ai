import unittest
from pathlib import Path

import numpy as np

from detect_video import detect_camera_obstruction

ROOT = Path(__file__).resolve().parents[1]


class CameraObstructedTests(unittest.TestCase):
    def test_dark_frame_is_obstructed(self):
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        hit = detect_camera_obstruction(img)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["class"], "camera_obstructed")
        self.assertGreaterEqual(hit["confidence"], 0.9)

    def test_normal_frame_ok(self):
        rng = np.random.default_rng(0)
        img = rng.integers(40, 220, size=(240, 320, 3), dtype=np.uint8)
        self.assertIsNone(detect_camera_obstruction(img))

    def test_night_with_structure_not_obstructed(self):
        # тёмный кадр, но с контурами/«фонарями» — как ночной CCTV
        img = np.full((240, 320, 3), 18, dtype=np.uint8)
        img[40:50, 20:300] = 90
        img[120:180, 140:200] = 160
        img[200:210, 60:80] = 200
        self.assertIsNone(detect_camera_obstruction(img))

    def test_real_night_raw_not_obstructed(self):
        path = ROOT / "datasets" / "open_manhole" / "_raw" / "818_2026_11_07_13_48_37.jpeg"
        if not path.is_file():
            self.skipTest("нет ночного raw-кадра")
        import cv2

        img = cv2.imread(str(path))
        self.assertIsNotNone(img)
        self.assertIsNone(detect_camera_obstruction(img))


if __name__ == "__main__":
    unittest.main()
