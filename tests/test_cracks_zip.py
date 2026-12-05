"""road_crack zip → dataset + UI wiring."""

from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from build_cracks_from_zip import _crack_label, build  # noqa: E402
from detect_video import list_finetune_weights  # noqa: E402
from training import CLASS_PRESETS, UI_TRAIN_CLASSES  # noqa: E402


class CracksZipTests(unittest.TestCase):
    def test_ui_has_road_crack(self):
        self.assertIn("road_crack", UI_TRAIN_CLASSES)
        self.assertIn("road_crack", CLASS_PRESETS)
        self.assertEqual(CLASS_PRESETS["road_crack"].get("zip_source"), "cracks_road.zip")

    def test_crack_label_keeps_only_id1(self):
        raw = "0 0.1 0.2 0.3 0.4\n1 0.5 0.5 0.2 0.1\n2 0.9 0.9 0.05 0.05\n"
        out = _crack_label(raw)
        self.assertEqual(out, "0 0.5 0.5 0.2 0.1\n")
        self.assertIsNone(_crack_label("0 0.1 0.2 0.3 0.4\n"))

    def test_build_tiny_zip(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            zpath = td_path / "mini.zip"
            # 1x1 png
            png = (
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
                b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00"
                b"\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
            )
            with zipfile.ZipFile(zpath, "w") as zf:
                for split, stem in (("train", "a"), ("valid", "b")):
                    zf.writestr(f"dataset/dataset/{split}/images/{stem}.png", png)
                    zf.writestr(
                        f"dataset/dataset/{split}/labels/{stem}.txt",
                        "1 0.5 0.5 0.4 0.4\n0 0.1 0.1 0.1 0.1\n",
                    )
            out = td_path / "road_crack"
            meta = build(zpath, out, n_train=1, n_val=1, seed=1)
            self.assertEqual(meta["train"], 1)
            self.assertEqual(meta["val"], 1)
            self.assertTrue((out / "data.yaml").is_file())
            lbl = next((out / "train" / "labels").glob("*.txt")).read_text(encoding="utf-8")
            self.assertTrue(lbl.startswith("0 "))
            self.assertNotIn("\n1 ", "\n" + lbl)

    def test_list_finetune_names(self):
        for p in list_finetune_weights():
            self.assertIn(p.name, {"dtp.pt", "road_crack.pt"})


if __name__ == "__main__":
    unittest.main()
