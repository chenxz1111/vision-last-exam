"""Exercise the inclusive center tolerance through the task's shell verifier."""
import json
import os
from decimal import Decimal
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TASK = Path(__file__).resolve().parents[2]


class TestDistance(unittest.TestCase):
    def test_center_distance(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp) / "logs"
            answer = Path(tmp) / "answer.json"
            env = dict(os.environ, VLE_WORKSPACE_DIR=tmp, VLE_LOG_DIR=str(logs),
                       VLE_PRED_FILE=str(answer), VLE_PYTHON=sys.executable)
            subprocess.run(["bash", str(TASK / "solution/solve.sh")],
                           env=env, cwd=tmp, check=True)
            oracle = json.loads(answer.read_text(encoding="utf-8"))

            def verify(raw, expected):
                answer.write_text(raw, encoding="utf-8")
                run = subprocess.run(["bash", str(TASK / "tests/test.sh")], env=env,
                                     cwd=tmp, text=True, capture_output=True, timeout=15)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertEqual((logs / "reward.txt").read_text().strip(), str(expected))
                report = json.loads((logs / "report.json").read_text(encoding="utf-8"))
                self.assertEqual(report["reward"], expected)
                return report

            # Construct both orders as text so a dict cannot hide the duplicate.
            raw = json.dumps(oracle)
            entries = oracle["views"]
            fields = [
                ("views", entries),
                ("view_02.png", entries["view_02.png"]),
                ("center_x", entries["view_02.png"]["center_x"]),
            ]
            for key, value in fields:
                member = f'"{key}": {json.dumps(value)}'
                self.assertIn(member, raw)
                escaped = f'"\\u{ord(key[0]):04x}{key[1:]}"'
                with self.subTest(escaped=key):
                    verify(raw.replace(json.dumps(key), escaped, 1), 1)
                aliases = (json.dumps(key), escaped, json.dumps(key + " "),
                           json.dumps(f"\t{key}\u00a0"))
                for alias in aliases:
                    invalid = f"{alias}: null"
                    for first in (True, False):
                        with self.subTest(key=key, alias=alias, invalid_first=first):
                            pair = (invalid, member) if first else (member, invalid)
                            report = verify(raw.replace(member, ", ".join(pair), 1), 0)
                            self.assertIn("duplicate", report.get("error", ""))

            target = oracle["views"]["view_02.png"]
            x, y = Decimal(str(target["center_x"])), Decimal(str(target["center_y"]))
            a, b = Decimal("19.2"), Decimal("5.6")  # a² + b² = 20²
            target.update(center_x="X", center_y="Y")
            template = json.dumps(oracle)
            step = Decimal("1e-18")
            cases = [
                ("oracle", x, y, 1),
                ("exact", x + a, y + b, 1),
                ("swapped", x + b, y + a, 1),
                ("inside", x + a - step, y + b, 1),
                ("outside", x + a + step, y + b, 0),
                ("swapped outside", x + b, y + a + step, 0),
                ("nonfinite", "NaN", y, 0),
                ("exponent", "-1e-999999999", y, 0),
            ]
            for name, px, py, expected in cases:
                with self.subTest(name=name):
                    # Emit decimal JSON tokens without passing through float.
                    raw = template.replace('"X"', str(px)).replace('"Y"', str(py))
                    report = verify(raw, expected)
                    if "per_view" in report:
                        self.assertEqual(report["per_view"]["view_02.png"]["pass"], bool(expected))


if __name__ == "__main__":
    unittest.main()
