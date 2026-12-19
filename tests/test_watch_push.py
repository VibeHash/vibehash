"""deploy/watch-push (vibehash.org/watch's alerts Worker): its own tests, in Node, against a real SQLite database.
Skipped where there's no Node 22.5 or later (node:sqlite)."""
from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "deploy" / "watch-push"


def node_with_sqlite() -> str | None:
    node = shutil.which("node")
    if not node:
        return None
    probe = subprocess.run([node, "-e", "require('node:sqlite')"], capture_output=True, timeout=30)
    return node if probe.returncode == 0 else None


class WatchPushTests(unittest.TestCase):
    @unittest.skipUnless(node_with_sqlite(), "needs Node 22.5+ (node:sqlite)")
    def test_the_worker(self):
        out = subprocess.run([node_with_sqlite(), "test.mjs"], cwd=HERE, capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(" passed", out.stdout)

    def test_the_page_and_the_worker_agree_on_the_address(self):
        page = (HERE.parent.parent / "docs" / "site" / "watch.html").read_text(encoding="utf-8")
        sw = (HERE.parent.parent / "docs" / "site" / "watch-sw.js").read_text(encoding="utf-8")
        config = (HERE / "wrangler.jsonc").read_text(encoding="utf-8")
        self.assertIn('"pattern": "watch-api.vibehash.org"', config)
        for text in (page, sw):
            self.assertIn('"https://watch-api.vibehash.org"', text)

    def test_wrangler_is_pinned(self):
        """A deploy runs on a computer signed in to the Cloudflare account with vibehash.org's DNS, so it must install
        the one wrangler release the lockfile names, checked by hash, and never fetch whatever npm has newest."""
        spec = json.loads((HERE / "package.json").read_text(encoding="utf-8"))
        version = spec["devDependencies"]["wrangler"]
        self.assertRegex(version, r"^\d+\.\d+\.\d+$", "pin one exact release, not a range")
        lock = json.loads((HERE / "package-lock.json").read_text(encoding="utf-8"))
        self.assertEqual(lock["packages"][""]["devDependencies"]["wrangler"], version, "run npm install to sync the lock")
        self.assertEqual(lock["packages"]["node_modules/wrangler"]["version"], version)
        for name, entry in lock["packages"].items():
            if not name or entry.get("link"):
                continue
            self.assertTrue(entry.get("integrity", "").startswith("sha512-"), f"{name} has no sha512 hash")
            self.assertTrue(entry.get("resolved", "").startswith("https://registry.npmjs.org/"), f"{name}: not from npm")
        for path in sorted(HERE.iterdir()):
            if path.suffix in {".md", ".js", ".mjs", ".sql", ".jsonc"}:
                self.assertFalse("npx wrangler" in path.read_text(encoding="utf-8"),
                                 f"{path.name}: write npx --no -- wrangler, which refuses to download")
