"""Список /api/videos без дублей одной media-записи."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app


class VideosDedupeTests(unittest.TestCase):
    def test_dedupes_same_recording_across_requests(self):
        requests = [
            {
                "id": "req-1",
                "updated_at": "2026-03-12T10:00:00+00:00",
                "status": "ready_for_review",
                "organization": "A",
                "videos": [
                    {"id": "rec-len30-0312-a", "camera_id": "KGD-LEN-30", "media_url": "/a.mp4"},
                    {"id": "rec-len30-0312-b", "camera_id": "KGD-LEN-30", "media_url": "/b.mp4"},
                ],
            },
            {
                "id": "req-2",
                "updated_at": "2026-03-12T12:00:00+00:00",
                "status": "ready_for_review",
                "organization": "B",
                "videos": [
                    {"id": "rec-len30-0312-a", "camera_id": "KGD-LEN-30", "media_url": "/a.mp4"},
                    {"id": "rec-len30-0312-b", "camera_id": "KGD-LEN-30", "media_url": "/b.mp4"},
                ],
            },
        ]
        with patch("app.list_requests", return_value=requests):
            client = TestClient(app)
            res = client.get("/api/videos")
        self.assertEqual(res.status_code, 200)
        vids = res.json()["videos"]
        ids = [v["id"] for v in vids]
        self.assertEqual(ids.count("rec-len30-0312-a"), 1)
        self.assertEqual(ids.count("rec-len30-0312-b"), 1)
        self.assertEqual(len(vids), 2)
        # более свежий request выигрывает
        by = {v["id"]: v for v in vids}
        self.assertEqual(by["rec-len30-0312-a"]["request_id"], "req-2")


if __name__ == "__main__":
    unittest.main()
