import json
import unittest
from pathlib import Path

from incidents import build_incident_feed, set_status

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "fixtures" / "manhole_demo.json"


class IncidentPipelineTests(unittest.TestCase):
    def test_zonegate_and_evidence_chain(self):
        payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
        feed = build_incident_feed(payload, class_filter="open_manhole")
        self.assertEqual(feed["stats"]["zone_dropped"], 1)
        self.assertEqual(feed["stats"]["incidents"], 1)
        inc = feed["incidents"][0]
        self.assertEqual(inc["class"], "open_manhole")
        self.assertGreaterEqual(inc["detection_count"], 2)
        self.assertEqual(inc["evidence_kind"], "repeated_frames")
        self.assertGreaterEqual(inc["confidence"], 0.9)
        self.assertEqual(inc["zone"], "roadway")
        self.assertEqual(inc["zone_ru"], "проезжая часть")
        self.assertIn("хронология", inc["killer_feature"])
        self.assertEqual(inc["status"], "new")
        self.assertTrue(inc.get("timeline"))
        self.assertTrue(str(inc.get("incident_id", "")).startswith("chs-"))

    def test_status_transition(self):
        payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
        inc = build_incident_feed(payload)["incidents"][0]
        updated = set_status(inc, "resolved")  # alias → closed (ТЗ §6)
        self.assertEqual(updated["status"], "closed")
        updated2 = set_status(inc, "on_check")
        self.assertEqual(updated2["status"], "on_check")
        with self.assertRaises(ValueError):
            set_status(inc, "nope")

    def test_card_has_tz_fields(self):
        payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
        inc = build_incident_feed(payload)["incidents"][0]
        for key in ("category", "municipality", "times", "video", "history", "sensors", "status_ru"):
            self.assertIn(key, inc)
        self.assertEqual(inc["times"].get("timezone"), "Europe/Kaliningrad")


if __name__ == "__main__":
    unittest.main()
