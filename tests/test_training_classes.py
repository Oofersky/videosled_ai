import unittest
from pathlib import Path

from training import CLASS_PRESETS, UI_TRAIN_CLASSES, discover_targets, TrainingTracker

ROOT = Path(__file__).resolve().parents[1]


class TrainingClassesTests(unittest.TestCase):
    def test_ui_only_two_classes(self):
        self.assertEqual(UI_TRAIN_CLASSES, ("dtp", "road_crack"))
        self.assertEqual(set(CLASS_PRESETS), {"dtp", "road_crack"})

    def test_zip_wired_to_models(self):
        self.assertEqual(CLASS_PRESETS["dtp"]["zip_source"], "avariya_dt.zip")
        self.assertEqual(CLASS_PRESETS["dtp"]["base_model"], "models/dtp.hf.pt")
        self.assertEqual(CLASS_PRESETS["road_crack"]["zip_source"], "cracks_road.zip")
        self.assertEqual(CLASS_PRESETS["road_crack"]["base_model"], "models/road_crack.hf.pt")

    def test_discover_targets(self):
        rows = discover_targets()
        self.assertEqual(len(rows), 2)
        by = {r["class_name"]: r for r in rows}
        self.assertEqual(by["dtp"]["zip"], "avariya_dt.zip")
        self.assertEqual(by["road_crack"]["zip"], "cracks_road.zip")

    def test_rejects_hidden_class(self):
        t = TrainingTracker(path=ROOT / "data" / "training" / "_test_jobs.json")
        with self.assertRaises(ValueError):
            t.start_auto("fire")


if __name__ == "__main__":
    unittest.main()
