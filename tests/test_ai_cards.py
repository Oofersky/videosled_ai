import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_cards import attach_cards  # noqa: E402
from detect_video import analyze_fixture_only  # noqa: E402


class CardTests(unittest.TestCase):
    def test_fallback_without_credentials(self):
        fixture = Path(__file__).resolve().parents[1] / "fixtures" / "example_labels.json"
        report = analyze_fixture_only(fixture, camera_id="cam-1", address="ул. Тест")
        with patch.dict("os.environ", {"GIGACHAT_CREDENTIALS": ""}, clear=False):
            out = asyncio.run(attach_cards(report))
        self.assertFalse(out["ai_used"])
        self.assertEqual(len(out["alerts"]), 0)  # unsupported legacy labels are ignored

    def test_merges_gigachat_cards(self):
        report = {
            "camera_id": "c1",
            "address": "ул. А",
            "detections": [{
                "class": "open_manhole", "label_ru": "Открытый люк",
                "confidence": 0.9, "time_seconds": 1.0,
            }],
        }
        fake = '[{"index":0,"urgency":"high","ai_card":"Люк открыт, срочно","assignee":"АВР"}]'

        async def fake_complete(*args, **kwargs):
            return fake

        with patch("ai_cards.gigachat_enabled", return_value=True), patch(
            "ai_cards.complete", side_effect=fake_complete
        ):
            out = asyncio.run(attach_cards(report))
        self.assertTrue(out["ai_used"])
        self.assertEqual(out["alerts"][0]["ai_card"], "Люк открыт, срочно")
        self.assertEqual(out["alerts"][0]["assignee"], "АВР")


if __name__ == "__main__":
    unittest.main()
