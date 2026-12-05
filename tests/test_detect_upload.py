"""API smoke: PDF upload → analyze → cameras (VideoAssistant)."""

from __future__ import annotations

import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app import app

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PDF = ROOT / "fixtures" / "requests" / "sample_mvd_lenina.pdf"


class RequestUploadTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_rejects_non_pdf(self):
        res = self.client.post(
            "/api/requests/upload",
            files={"file": ("x.txt", b"hello", "text/plain")},
        )
        self.assertEqual(res.status_code, 400)

    def test_upload_full_request_finds_cameras(self):
        if not SAMPLE_PDF.is_file():
            self.skipTest("нет sample PDF")
        res = self.client.post(
            "/api/requests/upload",
            files={"file": ("sample.pdf", SAMPLE_PDF.read_bytes(), "application/pdf")},
        )
        self.assertEqual(res.status_code, 200, res.text)
        req_id = res.json()["id"]
        row = None
        for _ in range(40):
            time.sleep(0.15)
            row = self.client.get(f"/api/requests/{req_id}").json()
            if row.get("status") != "analyzing":
                break
        self.assertIsNotNone(row)
        self.assertIn(row["status"], ("cameras_found", "needs_clarification", "ready_for_review"))
        ex = row.get("extracted") or {}
        self.assertTrue(ex.get("address"))
        self.assertEqual(ex.get("date"), "2026-12-04")
        if row["status"] == "cameras_found":
            match = row.get("camera_match") or {}
            self.assertTrue(match.get("primary") or match.get("alternatives"))


if __name__ == "__main__":
    unittest.main()
