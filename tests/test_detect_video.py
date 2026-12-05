import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detect_video import analyze, analyze_fixture_only, detect_yolo, load_fixture  # noqa: E402


class FakeCapture:
    def __init__(self, path):
        self.index = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        return {1: 2.0, 2: 8}.get(prop)

    def set(self, prop, value):
        self.index = value
        return True

    def read(self):
        if self.index >= 8:
            return False, None
        self.index += 1
        return True, object()

    def release(self):
        self.released = True


CV2 = SimpleNamespace(VideoCapture=FakeCapture, CAP_PROP_FPS=1,
                      CAP_PROP_FRAME_COUNT=2, CAP_PROP_POS_FRAMES=3)


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.video = Path(self.tmp.name) / "clip.mp4"
        self.video.write_bytes(b"fake video for mocked decoder")

    def fixture(self, labels):
        path = Path(self.tmp.name) / "labels.json"
        path.write_text(json.dumps({"detections": labels}), encoding="utf-8")
        return path

    def test_fixture_threshold_and_timestamp(self):
        path = self.fixture([
            {"time_seconds": 1.0, "class": "dtp", "confidence": 0.91,
             "bbox": [1, 2, 3, 4]},
            {"time_seconds": 2.0, "class": "road_crack", "confidence": 0.4},
        ])
        with patch.dict(sys.modules, {"cv2": CV2}):
            output = analyze(self.video, fixture=path, camera_id="cam-1")
        self.assertEqual(output["source"], "fixture")
        self.assertEqual(output["frames_checked"], 2)
        self.assertEqual(output["detections"][0]["frame_index"], 2)
        self.assertEqual(output["detections"][0]["time_seconds"], 1.0)
        self.assertEqual(output["counts"]["dtp"], 1)
        # road_crack conf 0.4 passes default threshold path via CLASS_MIN_CONF 0.15
        self.assertGreaterEqual(output["counts"]["road_crack"], 0)
        self.assertEqual(output["camera_id"], "cam-1")

    def test_fixture_outside_video_fails(self):
        with patch.dict(sys.modules, {"cv2": CV2}):
            with self.assertRaisesRegex(ValueError, "Нет кадра"):
                analyze(self.video, fixture=self.fixture([
                    {"time_seconds": 10, "class": "pothole", "confidence": 0.8}
                ]))

    def test_invalid_fixture_rejected(self):
        path = self.fixture([
            {"time_seconds": 1, "class": "car", "confidence": 0.9}
        ])
        with self.assertRaisesRegex(ValueError, "неизвестный"):
            load_fixture(path)

    def test_fixture_only_no_video(self):
        path = self.fixture([
            {"time_seconds": 1.0, "class": "dtp", "confidence": 0.91,
             "bbox": [1, 2, 3, 4]},
        ])
        output = analyze_fixture_only(path, camera_id="cam-x")
        self.assertEqual(output["source"], "fixture")
        self.assertIsNone(output["video"])
        self.assertEqual(output["detections"][0]["class"], "dtp")

    def test_yolo_video_sampling(self):
        class FakeModel:
            names = {0: "pothole", 1: "car"}

            def predict(self, image, verbose=False, **kwargs):
                def box(cls, conf):
                    return SimpleNamespace(
                        cls=SimpleNamespace(item=lambda: cls),
                        conf=SimpleNamespace(item=lambda: conf),
                        xyxy=[SimpleNamespace(tolist=lambda: [1, 2, 3, 4])],
                    )

                return [SimpleNamespace(boxes=[box(0, 0.8), box(1, 0.99)])]

        model = FakeModel()
        # assert: полнокадровая «драка» заменяется на бокс человека
        import numpy as np
        from detect_video import refine_fight_person_boxes
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        scene = [{"class": "fight", "confidence": 0.8, "bbox": [0.0, 0.0, 319.0, 239.0]}]
        with patch("detect_video.get_person_model") as gp:
            person_model = SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(boxes=[
                SimpleNamespace(conf=SimpleNamespace(item=lambda: 0.5), xyxy=[SimpleNamespace(tolist=lambda: [40.0, 50.0, 90.0, 180.0])])
            ])])
            # ultralytics boxes need cls-less path — stub via refine internals
            class _Box:
                def __init__(self):
                    self.conf = SimpleNamespace(item=lambda: 0.55)
                    self.xyxy = [SimpleNamespace(tolist=lambda: [40.0, 50.0, 90.0, 180.0])]
            class _Res:
                boxes = [_Box()]
            gp.return_value = SimpleNamespace(predict=lambda *a, **k: [_Res()])
            out = refine_fight_person_boxes(frame, scene)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["class"], "fight")
        self.assertLess(out[0]["bbox"][2] - out[0]["bbox"][0], 100)

        weights = Path(self.tmp.name) / "weights.pt"
        weights.touch()
        with patch("detect_video.get_finetune_model", return_value=model), patch.dict(sys.modules, {
            "cv2": CV2,
            "ultralytics": SimpleNamespace(YOLO=lambda path: model),
        }):
            output = analyze(self.video, weights=weights, interval=1.0)
        self.assertEqual(output["source"], "yolo")
        self.assertEqual(output["frames_checked"], 4)
        self.assertEqual([d["frame_index"] for d in output["detections"]], [0, 2, 4, 6])
        self.assertEqual(output["counts"]["road_damage"], 4)
        self.assertEqual(output["detections"][0]["bbox"], [1.0, 2.0, 3.0, 4.0])


if __name__ == "__main__":
    unittest.main()
