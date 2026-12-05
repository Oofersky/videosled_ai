import os
import unittest

from train_auth import check_credentials, make_token


class TrainAuthTests(unittest.TestCase):
    def test_admin_admin_default(self):
        os.environ["TRAIN_USER"] = "admin"
        os.environ["TRAIN_PASSWORD"] = "admin"
        os.environ["TRAIN_SECRET"] = "test-secret"
        self.assertTrue(check_credentials("admin", "admin"))
        self.assertFalse(check_credentials("admin", "wrong"))
        self.assertTrue(bool(make_token("admin")))


if __name__ == "__main__":
    unittest.main()
