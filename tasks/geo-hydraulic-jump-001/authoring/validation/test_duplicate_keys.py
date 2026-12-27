#!/usr/bin/env python3
"""Check raw prediction keys through the hydraulic-jump shell verifier."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TASK = Path(__file__).resolve().parents[2]


class DuplicateKeyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.logs = Path(tmp.name) / "logs"
        self.answer = Path(tmp.name) / "answer.json"
        self.env = dict(os.environ, VLE_WORKSPACE_DIR=tmp.name,
                        VLE_LOG_DIR=str(self.logs), VLE_PYTHON=sys.executable)
        subprocess.run(["bash", str(TASK / "solution/solve.sh")], env=self.env, check=True)
        self.oracle = json.loads(self.answer.read_text(encoding="utf-8"))

    def check(self, raw, expected):
        self.answer.write_text(raw, encoding="utf-8")
        run = subprocess.run(["bash", str(TASK / "tests/test.sh")], env=self.env,
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual((self.logs / "reward.txt").read_text().strip(), str(expected))
        report = json.loads((self.logs / "report.json").read_text(encoding="utf-8"))
        self.assertIs(report["passed"], bool(expected))
        if not expected:
            self.assertIn("duplicate", report.get("error", "").lower())

    def test_distinct_keys(self):
        # The same measurement name in different clips must remain legal.
        self.check(json.dumps(self.oracle), 1)
        reversed_items = dict(reversed(self.oracle.items()))
        raw = json.dumps(reversed_items).replace('"1"', r'"\u0031"', 1)
        self.check(raw, 1)

    def test_collisions(self):
        clips = self.oracle["estimates"]
        raw = json.dumps(self.oracle)
        fields = [
            (self.oracle, "froude_ascending_order"),
            (self.oracle, "estimates"),
            (clips, "1"),
            (clips["1"], "froude_number"),
            (clips["1"], "conjugate_depth_ratio"),
        ]
        for obj, key in fields:
            # Inject raw members. Constructing a dict first would hide duplicates.
            member = f'{json.dumps(key)}: {json.dumps(obj[key])}'
            self.assertIn(member, raw)
            escaped = f'"\\u{ord(key[0]):04x}{key[1:]}"'
            aliases = (json.dumps(key), escaped, json.dumps(key + " "),
                       json.dumps(f"\t{key}\u00a0"))
            for alias in aliases:
                extra = f"{alias}: null"
                for first in (True, False):
                    with self.subTest(key=key, alias=alias, invalid_first=first):
                        pair = (extra, member) if first else (member, extra)
                        self.check(raw.replace(member, ", ".join(pair), 1), 0)


if __name__ == "__main__":
    unittest.main()
