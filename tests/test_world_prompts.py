import unittest

from detect_video import WORLD_PROMPTS, canonical


class WorldPromptsTests(unittest.TestCase):
    def test_dtp_and_cracks(self):
        keys = [k for k, _ in WORLD_PROMPTS]
        self.assertEqual(keys, ["dtp", "road_crack"])
        for key, prompt in WORLD_PROMPTS:
            self.assertEqual(canonical(key), key)
            self.assertEqual(canonical(prompt), key)


if __name__ == "__main__":
    unittest.main()
