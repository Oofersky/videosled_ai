import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DtpZipBuildTests(unittest.TestCase):
    def test_yolo_label_from_norm_bbox(self):
        import sys

        sys.path.insert(0, str(ROOT / "scripts"))
        from build_dtp_from_zip import _to_yolo

        line = _to_yolo(0.1, 0.2, 0.5, 0.6)
        parts = line.split()
        self.assertEqual(parts[0], "0")
        self.assertAlmostEqual(float(parts[1]), 0.3, places=5)
        self.assertAlmostEqual(float(parts[2]), 0.4, places=5)
        self.assertAlmostEqual(float(parts[3]), 0.4, places=5)
        self.assertAlmostEqual(float(parts[4]), 0.4, places=5)

    def test_sample_dataset_early_stop_fast(self):
        import time

        from detect_video import sample_dataset_images
        from training import UI_TRAIN_CLASSES

        t0 = time.perf_counter()
        paths = sample_dataset_images(UI_TRAIN_CLASSES, limit=20, seed=3, prefer_raw=True, skip_blank=True)
        elapsed = time.perf_counter() - t0
        self.assertTrue(paths)
        self.assertLessEqual(len(paths), 20)
        # раньше blank-check жрал секунды на всём пуле
        self.assertLess(elapsed, 8.0, f"sample too slow: {elapsed:.2f}s")

    def test_zip_present_or_skip_smoke(self):
        z = ROOT / "avariya_dt.zip"
        if not z.is_file():
            self.skipTest("нет avariya_dt.zip")
        import sys

        sys.path.insert(0, str(ROOT / "scripts"))
        from build_dtp_from_zip import _read_rows
        import zipfile

        with zipfile.ZipFile(z) as zf:
            rows = _read_rows(zf)
        self.assertGreater(len(rows), 100)
        self.assertTrue(any(r["_source"] == "real" for r in rows))


if __name__ == "__main__":
    unittest.main()
