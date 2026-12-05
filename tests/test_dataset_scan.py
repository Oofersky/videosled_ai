"""Dataset / weights helpers (CHS scan API removed with VideoAssistant rebuild)."""

from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app import app
from detect_video import (
    list_finetune_weights,
    prefer_finetune_weights,
    sample_dataset_images,
    weights_for_event,
)

ROOT = Path(__file__).resolve().parents[1]


class DatasetScanTests(unittest.TestCase):
    def test_sample_picks_dtp(self):
        paths = sample_dataset_images(("dtp",), limit=8, seed=7)
        if not paths:
            self.skipTest("нет datasets/dtp")
        self.assertLessEqual(len(paths), 8)
        for p in paths:
            self.assertTrue(p.is_file())

    def test_prefer_finetune_known_weights(self):
        allowed = {"dtp.pt", "dtp_effects.pt", "road_crack.pt", "fight.pt"}
        for w in list_finetune_weights():
            self.assertIn(w.name, allowed)
        w = prefer_finetune_weights()
        if w is not None:
            self.assertIn(w.name, allowed)

    def test_weights_for_event_maps_hf_files(self):
        # assert: скачанные HF-веса подключены к классам события
        mapping = {
            "dtp": "dtp.pt",
            "fire": "dtp_effects.pt",
            "smoke": "dtp_effects.pt",
            "road_crack": "road_crack.pt",
            "road_damage": "road_crack.pt",
            "fight": "fight.pt",
        }
        for cls, name in mapping.items():
            paths = weights_for_event(cls)
            if not (ROOT / "models" / name).is_file():
                self.skipTest(f"нет models/{name}")
            self.assertTrue(paths, cls)
            self.assertEqual(paths[0].name, name)

    def test_cameras_city_catalog(self):
        client = TestClient(app)
        res = client.get("/api/cameras")
        self.assertEqual(res.status_code, 200)
        cams = res.json().get("cameras") or []
        self.assertGreaterEqual(len(cams), 15)
        self.assertTrue(any(c.get("id") == "KGD-LEN-30" for c in cams))
        self.assertTrue(all("bearing_deg" in c for c in cams))

    def test_history_and_sqlite_stats(self):
        client = TestClient(app)
        st = client.get("/api/stats")
        self.assertEqual(st.status_code, 200)
        self.assertIn("needs_clarification", st.json())
        h = client.get("/api/history?limit=5")
        self.assertEqual(h.status_code, 200)
        self.assertIn("history", h.json())


if __name__ == "__main__":
    unittest.main()
