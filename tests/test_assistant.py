"""Smoke checks for VideoAssistant core."""

from __future__ import annotations

import unittest
from pathlib import Path

from archive import find_recordings
from catalog import geocode_address, match_cameras
from pdf_analyze import regex_extract, validate_extracted

ROOT = Path(__file__).resolve().parents[1]


class CatalogTests(unittest.TestCase):
    def test_geocode_leninskiy(self):
        self.assertIsNotNone(geocode_address("Leninskiy prospekt, 30"))
        self.assertIsNotNone(geocode_address("Ленинский проспект, 30"))

    def test_match_primary(self):
        m = match_cameras(address="Ленинский проспект, 30", date_iso="2026-03-12")
        self.assertTrue(m["geocoded"])
        self.assertTrue(m["primary"] or m["alternatives"])

    def test_camera_count_tz(self):
        from catalog import load_cameras

        cams = load_cameras()
        self.assertGreaterEqual(len(cams), 15)


class PdfTests(unittest.TestCase):
    def test_regex_full(self):
        text = Path(ROOT / "fixtures/requests/sample_mvd_lenina.txt").read_text(encoding="utf-8")
        ex = regex_extract(text)
        self.assertEqual(ex["date"], "2026-12-04")
        self.assertEqual(ex["time_from"], "14:30")
        self.assertEqual(ex["time_to"], "15:15")
        self.assertTrue(ex.get("address"))

    def test_incomplete_needs_clarification(self):
        ex = {"address": "пр. Мира", "date": "2026-03-12", "time_from": None, "time_to": None}
        check = validate_extracted(ex)
        self.assertTrue(check["needs_clarification"])
        self.assertIn("time_range", check["missing"])

    def test_never_invent(self):
        check = validate_extracted({})
        self.assertIn("address", check["missing"])
        self.assertIn("date", check["missing"])


class ArchiveTests(unittest.TestCase):
    def test_find_lenina_clip(self):
        hits = find_recordings(
            camera_id="KGD-LEN-30",
            date_iso="2026-12-04",
            time_from="14:30",
            time_to="15:15",
        )
        self.assertTrue(hits)


if __name__ == "__main__":
    unittest.main()
