import unittest

from workspace import (
    analytics,
    delete_incident,
    ingest_signal,
    list_incidents,
    merge_video_feed,
    reset,
    update_status,
    update_task,
)


class WorkspaceMvpTests(unittest.TestCase):
    def setUp(self):
        reset()

    def test_seed_and_analytics(self):
        rows = list_incidents()
        self.assertGreaterEqual(len(rows), 3)
        a = analytics()
        self.assertEqual(a["unique_events"], len(rows))
        self.assertIn("by_status", a)
        smoke = next(r for r in rows if r["incident_id"] == "chs-0042")
        self.assertTrue(smoke.get("correlation", {}).get("count", 0) >= 1)

    def test_signal_reject_and_accept(self):
        with self.assertRaises(ValueError):
            ingest_signal({"source": "telemetry"})
        ok = ingest_signal(
            {
                "source": "manual",
                "type": "complaint",
                "event_at": "2026-12-04T12:00:00",
                "object_id": "obj-new",
                "label_ru": "Тест заявки",
            }
        )
        self.assertTrue(ok["accepted"])
        self.assertIn("incident", ok)

    def test_status_and_task(self):
        inc = list_incidents()[0]
        updated = update_status(inc["incident_id"], "confirmed")
        self.assertEqual(updated["status"], "confirmed")
        self.assertIn("диспетчер", updated["history"][-1]["actor"])
        tasked = update_task(
            inc["incident_id"],
            service="Водоканал",
            assignee="бригада-2",
            deadline="2026-12-05",
        )
        self.assertEqual(tasked["status"], "assigned")
        self.assertEqual(tasked["task"]["service"], "Водоканал")
        self.assertTrue(tasked["notifications"])

    def test_merge_dedupes_same_camera_class(self):
        before = len(list_incidents())
        feed = {
            "camera": {"camera_id": "CAM-X", "name": "X"},
            "incidents": [
                {
                    "incident_id": "chs-dup-1",
                    "class": "open_manhole",
                    "label_ru": "люк",
                    "camera_id": "CAM-X",
                    "object_id": "obj-gusev-cam",
                    "status": "new",
                    "frame_path": "fixtures/frames/demo_frame.jpeg",
                }
            ],
        }
        merge_video_feed(feed)
        merge_video_feed(feed)
        self.assertEqual(len(list_incidents()), before + 1)

    def test_merge_keeps_different_video_classes(self):
        before = len(list_incidents())
        base = {
            "camera": {"camera_id": "WEB-01", "name": "web"},
            "incidents": [
                {
                    "incident_id": "chs-crack",
                    "class": "road_crack",
                    "label_ru": "трещина",
                    "camera_id": "WEB-01",
                    "object_id": "obj-web",
                    "source": "video",
                    "status": "new",
                    "frame_path": "/uploads/a.jpg",
                }
            ],
        }
        other = {
            "camera": {"camera_id": "WEB-01", "name": "web"},
            "incidents": [
                {
                    "incident_id": "chs-dtp",
                    "class": "dtp",
                    "label_ru": "ДТП",
                    "camera_id": "WEB-01",
                    "object_id": "obj-web",
                    "source": "video",
                    "status": "new",
                    "frame_path": "/uploads/b.jpg",
                }
            ],
        }
        merge_video_feed(base)
        merge_video_feed(other)
        self.assertEqual(len(list_incidents()), before + 2)

    def test_delete(self):
        inc = list_incidents()[0]
        delete_incident(inc["incident_id"])
        self.assertIsNone(next((x for x in list_incidents() if x["incident_id"] == inc["incident_id"]), None))


if __name__ == "__main__":
    unittest.main()
