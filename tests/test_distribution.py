"""Check the exact user-facing archive without importing a developer installation."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "SKILL.md", "agents/openai.yaml", "references/auto-review.md",
    "references/calibration.md", "scripts/measure_page.py", "scripts/review.py",
    "scripts/session.py", "scripts/run.ps1", "scripts/page_checks.py",
}


class SharePackage(unittest.TestCase):
    def test_archive_contains_only_current_public_files(self):
        with ZipFile(ROOT / "handwriting-photo.zip") as z:
            self.assertIsNone(z.testzip())
            self.assertCountEqual(z.namelist(), ["handwriting-photo/" + name for name in FILES])
            for name in FILES:
                with self.subTest(name=name):
                    body = z.read("handwriting-photo/" + name).decode("utf8")
                    self.assertEqual(body.replace("\r\n","\n"), (ROOT / name).read_text(encoding="utf8"))
                    self.assertNotIn("my-" + "homework-photo", body)
                    self.assertNotRegex(body, r"(?i)(?:[c-z]:[\\/]users[\\/]|[/]users[/][^/]+/|IMG_\d{8}_)")

    def test_extracted_review_runs_outside_checkout(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "新用户 test"
            with ZipFile(ROOT / "handwriting-photo.zip") as z:
                for name in FILES:
                    target = dest / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(z.read("handwriting-photo/" + name))
            proc = subprocess.run([sys.executable, "-B", "-X", "utf8",
                                   str(dest / "scripts/session.py"), "--help"],
                                  cwd=temp, capture_output=True, encoding="utf8", timeout=30)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for cmd in ("start", "rate", "confirm", "status", "recheck", "reject", "finish"):
                self.assertIn(cmd, proc.stdout)


if __name__ == "__main__":
    unittest.main()
