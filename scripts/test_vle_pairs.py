"""Offline pair audit tests with a synthetic task and a native bash verifier."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from vle_inputs import AuditError, checksum, files_under
from vle_pairs import classify, main


A, B = b'{"x":1}', b'{"x":2}'
VERIFIER = r'''set -eu
here=$(dirname "$0")
test "$VLE_PRED_FILE" = "$VLE_WORKSPACE_DIR/answer.json"
if grep -q CRASH "$VLE_PRED_FILE"; then exit 7; fi
if test -d "$here/masks"; then (printf mask; cat "$here/gt.json") | cmp - "$here/masks/x.png"; fi
score=0
if test "$(<"$VLE_PRED_FILE")" = "$(<"$here/gt.json")"; then score=1; fi
echo "$score" > "$VLE_LOG_DIR/reward.txt"
echo "{\"reward\":$score}" > "$VLE_LOG_DIR/report.json"
'''


class PairTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.task = self.root / "tasks/demo"
        media = self.task / "environment/assets"
        media.mkdir(parents=True)
        (media / "x.png").write_bytes(b"before")
        (media / "y.png").write_bytes(b"fixed")
        (self.task / "instruction.md").write_text("Count.")
        (self.task / "task.toml").write_text('[metadata]\nmodality="multi_image"\n')
        self.tests = self.task / "tests"
        self.tests.mkdir()
        (self.tests / "test.sh").write_text(VERIFIER)
        (self.tests / "gt.json").write_bytes(A)
        for side, data in (("a", A), ("b", B)):
            (self.root / f"{side}.json").write_bytes(data)
            (self.root / f"answer_{side}.json").write_bytes(data + b"\n")
        (self.root / "new.png").write_bytes(b"after")
        self.case = dict(id="demo1", task="demo", kind="change", mechanism="add object",
                         evidence="manual count", gt_a="a.json", gt_b="b.json",
                         answer_a="answer_a.json", answer_b="answer_b.json",
                         files=[dict(name="x.png", path="new.png")])
        self.run_dir = self.root / "prepared"
        self.answers = self.root / "answers"
        self.answers.mkdir()
        self.out = self.root / "results"

    def cli(self, out, *args):
        with redirect_stdout(io.StringIO()):
            return main(list(map(str, ("--repo", self.root, "--out", out, *args))))

    def prepare(self, **updates):
        cases = self.root / "cases.json"
        cases.write_text(json.dumps([{**self.case, **updates}]))
        self.cli(self.run_dir, "prepare", "--cases", cases)
        self.seal = self.run_dir / "sealed.json"
        self.digest = checksum(self.seal)
        pair, = json.loads(self.seal.read_text())["pairs"]
        self.tickets = [t["ticket"] for t in pair["trials"]]

    def score(self, a=None, b=None, code=0):
        for ticket, data in zip(self.tickets, (a, b)):
            if data is not None:
                dest = self.answers / ticket
                dest.mkdir(exist_ok=True)
                (dest / "answer.json").write_bytes(data)
        result = self.cli(self.out, "score", "--run-dir", self.run_dir,
                          "--answers", self.answers, "--digest", self.digest)
        self.assertEqual(result, code)
        report = json.loads((self.out / "pairs.json").read_text())
        self.assertEqual(report["evidence"], "unverified_archive")
        row, = report["pairs"]
        self.assertEqual(report["counts"][row["kind"]], {row["status"]: 1})
        return row

    def test_change_and_blind_handoff(self):
        (self.root / "test.sh").write_text("exit 9")
        for base, data in ((self.tests, A), (self.root, B)):
            (base / "masks").mkdir()
            (base / "masks/x.png").write_bytes(b"mask" + data)
        original = files_under(self.tests)
        self.prepare()
        self.assertEqual(len(set(self.tickets)), 2)
        for ticket, data in zip(self.tickets, (b"before", b"after")):
            path = self.run_dir / "inputs" / ticket
            self.assertEqual({k: (path / k).read_bytes() for k in files_under(path)},
                             {"instruction.md": b"Count.", "workspace/x.png": data,
                              "workspace/y.png": b"fixed"})
        self.assertEqual(set(files_under(self.run_dir / "private/demo1")),
                         {"gt.json", "masks/x.png"})
        row = self.score(A, B)
        self.assertEqual(row["status"], "specific")
        self.assertEqual(row["matrix"], [[1, 0], [0, 1]])
        self.assertEqual(files_under(self.tests), original)

    def test_invariant(self):
        self.prepare(kind="invariant", gt_b="a.json", answer_b="answer_a.json",
                     mechanism="recolor")
        row = self.score(A, A + b"\n")
        self.assertEqual(row["status"], "stable")
        self.assertEqual(row["matrix"], [[1, 1], [1, 1]])
        self.assertFalse(row["same_bytes"])

    def test_repeated_answer_checks_matrix_orientation(self):
        self.prepare()
        row = self.score(B, B)
        self.assertEqual(row["matrix"], [[0, 0], [1, 1]])
        self.assertEqual(row["status"], "b_only")
        self.assertTrue(row["same_bytes"])

    def test_other_relations(self):
        for matrix, expected in (([[0, 1], [1, 0]], "swapped"),
                                 ([[1, 1], [0, 1]], "cross_accepted"),
                                 ([[1, 1], [0, 0]], "a_only"),
                                 ([[0, 0], [0, 0]], "neither")):
            self.assertEqual(classify("change", matrix), expected)

    def test_invariant_disagreement(self):
        for matrix in ([[1, 0], [0, 1]], [[1, 0], [1, 1]], [[1, 1], [0, 1]]):
            self.assertEqual(classify("invariant", matrix), "invariant_disagreement")

    def test_private_mask_is_not_an_input(self):
        for base, data in ((self.tests, A), (self.root, B)):
            (base / "masks").mkdir()
            (base / "masks/x.png").write_bytes(b"mask" + data)
        for i, base in enumerate((self.tests, self.root)):
            self.run_dir = self.root / f"leak-{i}"
            with self.assertRaisesRegex(AuditError, "duplicates private"):
                self.prepare(files=[dict(name="x.png", path=str(base / "masks/x.png"))])

    def test_annotation_only_edit_is_rejected(self):
        (self.task / "environment/assets/x.csv").write_text("0")
        (self.root / "v.csv").write_text("1")
        with self.assertRaisesRegex(AuditError, "only replace media"):
            self.prepare(files=[dict(name="x.csv", path="v.csv")])

    def test_missing_is_not_zero(self):
        self.prepare()
        row = self.score(A)
        self.assertEqual(row["status"], "missing")
        self.assertIsNone(row["matrix"])
        self.assertIsNone(row["answer_sha256"][1])

    def test_verifier_failure_is_not_zero(self):
        self.prepare()
        row = self.score(A, b"CRASH", code=2)
        self.assertEqual(row["status"], "error")
        self.assertIsNone(row["matrix"])

    def test_link_to_private_answer_is_an_error(self):
        self.prepare()
        dest = self.answers / self.tickets[1]
        dest.mkdir()
        (dest / "answer.json").symlink_to(self.run_dir / "private/demo1/gt.json")
        row = self.score(A, code=2)
        self.assertEqual(row["status"], "error")
        self.assertIsNone(row["matrix"])

    def test_invalid_controls_leave_no_handoff(self):
        (self.root / "bool.json").write_text('{"x":true}')
        (self.root / "same.png").write_bytes(b"before")
        cases = [dict(gt_a="bool.json"), dict(answer_b="answer_a.json"), dict(kind="invariant"),
                 dict(files=[]), dict(files=[dict(name="x.png", path="same.png")])]
        for key in ("gt_a", "gt_b", "answer_a", "answer_b"):
            leak = self.root / f"{key}.png"
            leak.write_bytes((self.root / self.case[key]).read_bytes())
            cases.append(dict(files=[dict(name="x.png", path=leak.name)]))
        for i, updates in enumerate(cases):
            with self.subTest(updates=updates):
                self.run_dir = self.root / f"attempt-{i}"
                with self.assertRaises(AuditError):
                    self.prepare(**updates)
                self.assertFalse(self.run_dir.exists())

    def test_drift_blocks_scoring(self):
        self.prepare()
        inputs = self.run_dir / "inputs"
        trial = inputs / self.tickets[0]

        def rejected(path):
            with self.subTest(path=path):
                self.out = self.root / f"results-{path.name}"
                with self.assertRaises(AuditError):
                    self.score()
                self.assertFalse(self.out.exists())

        for path in (self.seal, self.tests / "test.sh", self.task / "instruction.md",
                     trial / "workspace/x.png", self.run_dir / "private/demo1/gt.json"):
            data = path.read_bytes()
            path.write_bytes(data + b" ")
            rejected(path)
            path.write_bytes(data)
        for path in (inputs / "extra", trial / "workspace/hint", self.answers / "unknown"):
            path.mkdir()
            rejected(path)
            path.rmdir()


if __name__ == "__main__":
    unittest.main()
