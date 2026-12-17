"""Unit tests for user account registration and authentication."""

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.auth import AuthError, authenticate_user, register_user


class TestAuth(unittest.TestCase):
    def test_register_and_authenticate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "accounts.db"
            user = register_user(
                username="priya_demo",
                full_name="Priya Sharma",
                email="priya@example.com",
                password="securePassword123",
                role="Student",
                db_path=db_path,
            )
            self.assertEqual(user.username, "priya_demo")

            logged_in = authenticate_user("priya_demo", "securePassword123", db_path=db_path)
            self.assertEqual(logged_in.email, "priya@example.com")
            logged_in_email = authenticate_user("priya@example.com", "securePassword123", db_path=db_path)
            self.assertEqual(logged_in_email.username, "priya_demo")

            with self.assertRaises(AuthError):
                register_user("priya_demo", "Priya", "other@example.com", "securePassword123", db_path=db_path)

            with self.assertRaises(AuthError):
                authenticate_user("priya_demo", "wrongpass", db_path=db_path)


if __name__ == "__main__":
    unittest.main()
