"""P0 archive index / FOV exclude / request type / clip window — no network."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from archive import coverage_report, find_recordings  # noqa: E402
from archive_index import load_index  # noqa: E402
from catalog import match_cameras  # noqa: E402
from clip_extract import expand_window  # noqa: E402
from pdf_analyze import infer_request_type, regex_extract  # noqa: E402
from result_codes import MSG_NO_CAMERAS, explain  # noqa: E402


class ArchiveIndexTests(unittest.TestCase):
    def test_demo_index_present(self):
        idx = load_index()
        self.assertGreaterEqual(len(idx.get("recordings") or []), 1)

    def test_fight_day_finds_pobedy_legacy_recording(self):
        from archive import coverage_report
        cov = coverage_report(
            camera_id="KGD-POB-01",
            date_iso="2026-03-12",
            time_from="18:20",
            time_to="18:50",
        )
        self.assertEqual(cov["code"], "ok", cov)
        self.assertTrue(cov["recordings"])
        self.assertTrue(
            any("fight" in str(r.get("media_url") or "") for r in cov["recordings"]),
            cov["recordings"],
        )

    def test_fire_day_finds_chern_fire_video(self):
        cov = coverage_report(
            camera_id="KGD-CHR-05",
            date_iso="2026-12-04",
            time_from="12:00",
            time_to="13:00",
        )
        self.assertEqual(cov["code"], "ok", cov)
        self.assertTrue(
            any("fire_chern" in str(r.get("media_url") or "") for r in cov["recordings"]),
            cov["recordings"],
        )

    def test_demo_archive_has_three_or_more_cameras_and_source_files(self):
        root = Path(__file__).resolve().parents[1] / "fixtures" / "demo_archive"
        camera_dirs = [p for p in root.iterdir() if p.is_dir()]
        self.assertGreaterEqual(len(camera_dirs), 3)
        self.assertTrue(all(list(camera.rglob("*.mp4")) for camera in camera_dirs))
        indexed = [r for r in load_index().get("recordings", []) if r.get("source_id") == "demo_fs"]
        self.assertGreaterEqual(len(indexed), 5)
        self.assertTrue(all(r.get("date") and r.get("time_from") and r.get("available") for r in indexed))
        self.assertGreaterEqual(len({r.get("camera_id") for r in indexed}), 3)
        self.assertTrue(all(r.get("media_duration_sec", 0) < 60 for r in indexed))
        self.assertTrue(all(r.get("duration_sec") == 3600 for r in indexed))

    def test_find_len30_window(self):
        hits = find_recordings(
            camera_id="KGD-LEN-30",
            date_iso="2026-12-04",
            time_from="14:20",
            time_to="14:40",
        )
        self.assertTrue(hits, "expected layout segment 14:00 covering 14:20–14:40")
        self.assertTrue(all(h.get("available") for h in hits))

    def test_demo_reindex_contains_only_existing_camera_files(self):
        from archive_index import reindex

        index = reindex(source_ids=["demo_fs"])
        camera_ids = {r.get("camera_id") for r in index.get("recordings", [])}
        self.assertEqual(
            camera_ids,
            {p.name for p in (Path(__file__).resolve().parents[1] / "fixtures" / "demo_archive").iterdir() if p.is_dir()},
        )
        self.assertTrue(all(r.get("duration_sec") == 3600 for r in index["recordings"]))

    def test_event_request_does_not_enter_review_with_only_source_segments(self):
        from app import app
        from fastapi.testclient import TestClient
        from unittest.mock import patch

        client = TestClient(app)
        req_id = "demo-event-review-gate"
        request_row = {
            "id": req_id,
            "status": "cameras_found",
            "organization": "test",
            "extracted": {
                "request_type": "event", "event_types": ["dtp"],
                "date": "2026-12-04", "time_from": "14:30", "time_to": "15:15",
            },
            "warnings": [], "videos": [], "search_history": [],
            "camera_match": {},
        }
        recordings = [{
            "id": "recording-demo", "camera_id": "KGD-LEN-30",
            "path": "/not-present/demo.mp4", "media_url": "/fixtures/demo.mp4",
            "date": "2026-12-04", "time_from": "14:00", "time_to": "15:00",
            "start_iso": "2026-12-04T14:00:00", "end_iso": "2026-12-04T15:00:00",
            "duration_sec": 3600, "media_duration_sec": 30,
            "available": True, "source_id": "demo_fs", "demo": True,
        }]
        with patch("app.get_request", return_value=request_row), \
             patch("app.load_cameras", return_value=[{"id": "KGD-LEN-30", "archive_dates": [], "archive_always": True}]), \
             patch("app.coverage_report", return_value={"code": "ok", "detail": None, "recordings": recordings}), \
             patch("app.extract_for_request", return_value={"clips": [{
                 **recordings[0], "media_url": "/uploads/clips/demo.mp4", "extract_status": "ok",
                 "extracted_path": "/tmp/demo.mp4",
             }], "window": {}}), \
             patch("app.ROOT", Path("/tmp")), \
             patch("pathlib.Path.is_file", return_value=True), \
             patch("app.analyze", side_effect=RuntimeError("weights unavailable")), \
             patch("app.list_finetune_weights", return_value=[Path("/tmp/dtp.pt")]), \
             patch("app.update_request", side_effect=lambda _rid, patch_data: {**request_row, **patch_data}):
            response = client.post(f"/api/requests/{req_id}/select-camera", json={"camera_id": "KGD-LEN-30"})

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "cameras_found")
        self.assertEqual(response.json()["videos"][0]["analysis_status"], "error")
        self.assertNotEqual(response.json()["status"], "ready_for_review")
        self.assertEqual(response.json()["event_analysis"]["error_count"], 1)
        self.assertEqual(response.json()["event_analysis"]["clip_ready_count"], 0)

    def test_event_request_cannot_confirm_unverified_archive_segment(self):
        from app import app
        from fastapi.testclient import TestClient
        from unittest.mock import patch

        client = TestClient(app)
        row = {
            "id": "demo-event-confirm-gate", "status": "ready_for_review",
            "extracted": {"request_type": "event", "event_types": ["dtp"]},
            "videos": [{"id": "source-segment", "media_url": "/fixtures/demo.mp4"}],
        }
        with patch("app.get_request", return_value=row):
            response = client.post(
                f"/api/requests/{row['id']}/confirm-video",
                json={"video_id": "source-segment"},
            )
        self.assertEqual(response.status_code, 409)

    def test_archive_retention_other_day(self):
        cov = coverage_report(
            camera_id="KGD-LEN-30",
            date_iso="2020-01-01",
            time_from="14:00",
            time_to="15:00",
        )
        self.assertEqual(cov["code"], "archive_retention")
        self.assertTrue(cov.get("detail"))


class CameraMatchTests(unittest.TestCase):
    def test_anpr_excluded_from_primary(self):
        m = match_cameras(address="Ленинский проспект, 30", date_iso="2026-12-04")
        ids = {c["id"] for c in m["primary"]}
        self.assertIn("KGD-LEN-30", ids)
        self.assertNotIn("KGD-LEN-10", ids)  # ANPR

    def test_no_cameras_message(self):
        m = match_cameras(address="Донское, Дивная 1А", date_iso="2026-12-04")
        # may have DON camera — use impossible street
        m2 = match_cameras(address="ул. Несуществующая, 999", date_iso="2026-12-04")
        self.assertFalse(m2["geocoded"])
        self.assertEqual(m2["outcome"]["code"], "address_unresolved")

    def test_msg_constant(self):
        self.assertIn("подключённых источниках", MSG_NO_CAMERAS.lower())


class PdfTypeTests(unittest.TestCase):
    def test_event_dtp(self):
        t, ev, _ = infer_request_type("Просим найти ДТП с двумя автомобилями", None)
        self.assertEqual(t, "event")
        self.assertIn("dtp", ev)

    def test_event_fight(self):
        t, ev, _ = infer_request_type("Зафиксирована драка у остановки, просим проверить эпизод", None)
        self.assertEqual(t, "event")
        self.assertIn("fight", ev)

    def test_period(self):
        t, _, _ = infer_request_type(
            "Просим предоставить видеозаписи за период с 14:20 до 14:40", None
        )
        self.assertEqual(t, "period")

    def test_regex_fields(self):
        text = "Организация: МВД\nАдрес: пр. Ленинский, 30\nДата: 04.12.2026\n14:20 14:40\nОписание: ДТП"
        ex = regex_extract(text)
        self.assertEqual(ex["date"], "2026-12-04")
        self.assertEqual(ex["request_type"], "event")


class ClipWindowTests(unittest.TestCase):
    def test_pad_not_replacing_official(self):
        w = expand_window("2026-12-04", "14:20", "14:40", pad_minutes=10)
        self.assertEqual(w["official_from"], "14:20")
        self.assertEqual(w["official_to"], "14:40")
        self.assertEqual(w["search_from"], "14:10")
        self.assertEqual(w["search_to"], "14:50")
        self.assertEqual(w["pad_minutes"], 10)

    def test_explain_codes(self):
        self.assertEqual(explain("no_cameras_in_sources")["message"], MSG_NO_CAMERAS)


if __name__ == "__main__":
    unittest.main()
