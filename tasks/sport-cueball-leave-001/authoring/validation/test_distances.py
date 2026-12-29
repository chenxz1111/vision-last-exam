"""Run directly with Python 3.10+ from a task checkout. No video required."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TASK = Path(__file__).resolve().parents[2]


class DistanceTests(unittest.TestCase):
    def check_reward(self, offsets, expected):
        gt = json.loads((TASK / "tests/gt.json").read_text())["shots"]
        shots = {}
        for key, (x, y) in gt.items():
            dx, dy = offsets.get(key, (0.0, 0.0))
            shots[key] = [round(x + dx, 4), round(y + dy, 4)]
        return self.check_json(json.dumps({"shots": shots}), expected)

    def check_json(self, answer, expected, valid=True):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            log = work / "log"
            (work / "answer.json").write_text(answer)
            subprocess.run(
                ["bash", str(TASK / "tests/test.sh")],
                env={**os.environ, "VLE_PYTHON": sys.executable,
                     "VLE_WORKSPACE_DIR": str(work), "VLE_LOG_DIR": str(log)},
                cwd=work, check=True, capture_output=True, text=True,
            )
            report = json.loads((log / "report.json").read_text())
            self.assertEqual(report["valid_format"], valid)
            self.assertEqual(int((log / "reward.txt").read_text()), expected)
            self.assertEqual(report["reward"], expected)
            return report

    def check_token(self, shot, axis, token, expected, valid=True):
        # Insert the literal directly, without a float round trip in the test.
        shots = json.loads((TASK / "tests/gt.json").read_text())["shots"]
        shots[shot][axis] = "TOKEN"
        answer = json.dumps({"shots": shots}).replace('"TOKEN"', token)
        self.check_json(answer, expected, valid)

    def test_equivalent_mean_literals(self):
        # Exact integer square-root bounds put the means on opposite sides
        # of the cutoff. Trailing zeros on x1 or y8 preserve the input.
        cases = (
            (1, '[[0.333372,0.383002],[0.917076,0.189602],[0.978476,0.770802],'
                '[0.552584,0.311681],[0.708385,0.792564],[0.529572,0.462102],'
                '[0.283056,0.5855],[0.8592,0.9003]]'),
            (0, '[[0.3065452,0.3830002],[0.8902452,0.1896002],[0.9516449,0.7708002],'
                '[0.6072449,0.2082786],[0.7867449,0.6861786],[0.5027449,0.4622786],'
                '[0.3622451,0.5855],[0.9409843,0.9003]]'),
        )
        for expected, points in cases:
            rows = json.loads(points, parse_float=str)
            fields = [f'"{i}":[{x},{y}]' for i, (x, y) in enumerate(rows, 1)]
            answer = '{"shots":{' + ','.join(fields) + '}}'
            for variant in (
                answer,
                answer.replace(',', '0000,', 1),
                answer.replace('0.9003]', '0.9003000000]'),
            ):
                with self.subTest(expected=expected, variant=variant):
                    self.check_json(variant, expected)

    def test_literal_max_boundary(self):
        self.check_token("1", 0, "0.3768", 1)
        self.check_token("1", 0, "0.37680000000000001", 0)
        self.check_token("1", 0, "0.3768" + "0" * 30 + "1", 0)

    def test_tiny_perpendicular_offset(self):
        shots = json.loads((TASK / "tests/gt.json").read_text())["shots"]
        shots["1"] = [0.3768, "Y"]
        answer = json.dumps({"shots": shots}).replace('"Y"', "0.38300000000000001")
        self.check_json(answer, 0)

    def test_invalid_coordinates(self):
        for shot, axis, token in [
            ("8", 1, "true"),
            ("1", 0, '"0.2268"'),
            ("1", 0, "1" + "0" * 320),
            ("8", 1, "1.00000000000000001"),
            ("1", 0, "-1e-400"),
            ("1", 0, "NaN"),
            ("1", 0, "Infinity"),
        ]:
            with self.subTest(token=token):
                self.check_token(shot, axis, token, 0, valid=False)

    def test_numeric_tokens(self):
        self.check_token("8", 1, "1", 1)
        self.check_token("1", 0, "3768e-4", 1)

    def test_long_max_boundary(self):
        self.check_token("1", 0, "0.3768" + "0" * 1020, 1)
        self.check_token("1", 0, "0.3768" + "0" * 1020 + "1", 0)
        shots = json.loads((TASK / "tests/gt.json").read_text())["shots"]
        shots["1"] = [0.3768, "Y"]
        answer = json.dumps({"shots": shots})
        self.check_json(answer.replace('"Y"', "0.3830" + "0" * 508 + "1"), 0)

    def test_long_mean_boundary(self):
        shots = json.loads((TASK / "tests/gt.json").read_text())["shots"]
        for key, (x, y) in shots.items():
            shots[key] = [round(x + 0.08, 4), y]
        # The two opposite shifts cancel exactly, leaving the mean at 0.08.
        shots["1"] = ["X", "Y"]
        shots["2"][0] = "Z"
        raw = json.dumps({"shots": shots})
        raw = raw.replace('"X"', "0.3068" + "0" * 508 + "1")
        raw = raw.replace('"Z"', "0.8904" + "9" * 509)
        self.check_json(raw.replace('"Y"', "0.3830"), 1)
        self.check_json(raw.replace('"Y"', "0.3830" + "0" * 508 + "1"), 0)

    def test_reference(self):
        self.check_reward({}, 1)

    def test_inside_mean(self):
        # (7 * hypot(0.08, 0.04) + 0.0139) / 8 < 0.08.
        offsets = {str(i): (0.08, 0.04) for i in range(1, 8)}
        offsets["8"] = (0.0139, 0.0)
        self.assertLess(self.check_reward(offsets, 1)["mean_dist"], 0.08)

    def test_outside_max(self):
        # hypot(0.15, 0.0001) > 0.15 even though both round to 0.150000.
        self.assertGreater(self.check_reward({"1": (0.15, 0.0001)}, 0)["max_dist"], 0.15)

    def test_inclusive_max(self):
        self.check_reward({"1": (0.15, 0.0)}, 1)

    def test_inclusive_mean_and_just_outside(self):
        offsets = {str(i): (0.08, 0.0) for i in range(1, 9)}
        self.check_reward(offsets, 1)
        offsets["1"] = (0.0801, 0.0)
        self.check_reward(offsets, 0)


if __name__ == "__main__":
    unittest.main()
