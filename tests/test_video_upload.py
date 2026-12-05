"""Upload local video for AI annotate (TZ smoke)."""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app as app_module  # noqa: E402


class _Upload:
    def __init__(self, name: str, data: bytes):
        self.filename = name
        self._data = data

    async def read(self) -> bytes:
        return self._data


class VideoUploadTests(unittest.TestCase):
    def test_upload_writes_clip_and_meta(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data" / "uploads") as temp:
            clips = Path(temp) / "clips"
            clips.mkdir(parents=True)
            with patch.object(app_module, "CLIPS_DIR", clips):
                out = asyncio.run(app_module.api_upload_video(_Upload("left_clip.mp4", b"fake-mp4")))
            video = out["video"]
            self.assertTrue(video["uploaded"])
            self.assertTrue(video["auto_detect"])
            self.assertIsNone(video["event"])
            self.assertTrue(video["media_url"].startswith("/uploads/clips/"))
            files = list(clips.glob("*.mp4"))
            self.assertEqual(len(files), 1)
            self.assertEqual(files[0].read_bytes(), b"fake-mp4")
            meta = json.loads(next(clips.glob("*.meta.json")).read_text(encoding="utf-8"))
            self.assertEqual(meta["id"], video["id"])


if __name__ == "__main__":
    unittest.main()
