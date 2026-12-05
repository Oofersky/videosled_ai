import tempfile
import time
import unittest
from pathlib import Path

from training import TrainingTracker


class TrainingTrackerTests(unittest.TestCase):
    def test_metrics_read_from_job_specific_results_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = TrainingTracker(root / "jobs.json")
            job = {
                "id": "train-test",
                "progress": {"epoch": 0},
                "metrics_history": [],
                "log": [],
            }
            data = {"jobs": [job]}
            tracker._write(data)
            results = root / "run" / "results.csv"
            results.parent.mkdir()
            results.write_text(
                "epoch,train/box_loss,metrics/mAP50(B)\n0,1.25,0.42\n",
                encoding="utf-8",
            )
            tracker._sync_results_csv("train-test", 30, "dtp", results)
            updated = tracker.get("train-test")
            self.assertEqual(updated["progress"]["epoch"], 1)
            self.assertAlmostEqual(updated["progress"]["map50"], 0.42)

    def test_simulated_run_completes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracker = TrainingTracker(Path(tmp) / "jobs.json")
            job = tracker.start(epochs=3, mode="simulated")
            self.assertEqual(job["status"], "queued")
            deadline = time.time() + 8
            final = None
            while time.time() < deadline:
                final = tracker.get(job["id"])
                if final and final["status"] == "completed":
                    break
                time.sleep(0.2)
            self.assertIsNotNone(final)
            self.assertEqual(final["status"], "completed")
            self.assertEqual(final["progress"]["epoch"], 3)
            self.assertEqual(len(final["metrics_history"]), 3)


if __name__ == "__main__":
    unittest.main()
