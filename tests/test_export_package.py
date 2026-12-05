"""Local-only export package behavior for selected archive episodes."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import export_package  # noqa: E402


class ExportPackageTests(unittest.TestCase):
    def test_selected_episodes_are_copied_and_listed(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data" / "uploads") as temp:
            temp_dir = Path(temp)
            source_a = temp_dir / "a.mp4"
            source_b = temp_dir / "b.mp4"
            source_a.write_bytes(b"episode-a")
            source_b.write_bytes(b"episode-b")
            videos = [
                {"id": "a", "media_url": source_a.relative_to(ROOT).as_posix(), "path": "a.mp4", "camera_id": "CAM-1"},
                {"id": "b", "media_url": source_b.relative_to(ROOT).as_posix(), "path": "b.mp4", "camera_id": "CAM-2"},
            ]
            with patch.object(export_package, "EXPORT_DIR", temp_dir / "exports"), patch.object(
                export_package, "_snapshot", return_value=False
            ):
                result = export_package.build_export_package({"id": "request-1", "extracted": {}}, videos[0], selected_videos=videos)
                zip_path = Path(result["_zip_path"])
                result = export_package.finalize_export_package(result)

            export_dir = ROOT / result["export_dir"]
            self.assertEqual((export_dir / "media" / "a_a.mp4").read_bytes(), b"episode-a")
            self.assertEqual((export_dir / "media" / "b_b.mp4").read_bytes(), b"episode-b")
            manifest = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["selected_video_ids"], ["a", "b"])
            self.assertEqual([item["id"] for item in manifest["videos"]], ["a", "b"])
            self.assertEqual(manifest["videos"][1]["file"], "media/b_b.mp4")
            self.assertTrue((export_dir / "a.txt").exists())
            self.assertTrue((export_dir / "b.txt").exists())
            with zipfile.ZipFile(zip_path) as archive:
                self.assertIn("media/b_b.mp4", archive.namelist())

    def test_request_export_download_endpoint_uses_persisted_package_filename(self):
        import asyncio
        from fastapi import HTTPException
        import app as app_module

        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            exports = Path(temp) / "data" / "uploads" / "exports"
            exports.mkdir(parents=True)
            zipped = exports / "request-1.zip"
            zipped.write_bytes(b"zip")
            with patch.object(app_module, "ROOT", Path(temp)), patch.object(app_module, "get_request", return_value={
                "id": "request-1",
                "export_package": {"zip_url": "/api/requests/request-1/export.zip", "file_name": "request-1.zip"},
            }):
                response = asyncio.run(app_module.api_download_export("request-1"))
            self.assertEqual(str(response.path), str(zipped.resolve()))
        with patch.object(app_module, "get_request", return_value={"id": "request-1", "export_package": {}}):
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(app_module.api_download_export("request-1"))
        self.assertEqual(raised.exception.status_code, 404)

    def test_rejects_file_outside_local_media_roots(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            outside = Path(temp) / "outside.mp4"
            outside.write_bytes(b"not allowed")
            with patch.object(export_package, "EXPORT_DIR", Path(temp) / "exports"):
                with self.assertRaises(FileNotFoundError):
                    export_package.build_export_package(
                        {"id": "request-2"},
                        {"id": "bad", "media_url": outside.relative_to(ROOT).as_posix()},
                    )

    def test_event_clip_url_resolves_to_local_uploads_file(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data" / "uploads") as temp:
            temp_dir = Path(temp)
            clip = temp_dir / "event.mp4"
            clip.write_bytes(b"event clip")
            video = {
                "id": "event-1",
                "media_url": "/uploads/clips/event.mp4",
                "extracted_path": str(clip),
                "camera_id": "CAM-1",
                "event_clip_status": "ok",
            }
            with patch.object(export_package, "EXPORT_DIR", temp_dir / "exports"), patch.object(
                export_package, "_snapshot", return_value=False
            ):
                result = export_package.build_export_package(
                    {"id": "request-event", "extracted": {}}, video
                )
            exported = ROOT / result["export_dir"] / "media" / "event-1_event.mp4"
            self.assertEqual(exported.read_bytes(), b"event clip")


if __name__ == "__main__":
    unittest.main()
