"""Offline tests using synthetic IDs and no task or media files."""

import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import audit_source_splits as tool


def manifest(gallery, test, axes=("recording",)):
    rows = []
    for side, items in (("gallery", gallery), ("test", test)):
        for i, origins in enumerate(items):
            rows.append(dict(side=side, id=side + str(i), sources=dict(zip(axes, origins))))
    return dict(version=1, axes=list(axes), items=rows)


def single(gallery, test):
    return manifest([[item] for item in gallery], [[item] for item in test])


class AuditTests(unittest.TestCase):
    def test_provider_and_axis_namespaces(self):
        data = manifest([[["A:1"], ["B:2"]]], [[["B:2"], ["A:1"]]], ("clip", "speaker"))
        self.assertEqual(tool.audit(data)["status"], "disjoint")
        self.assertEqual(tool.audit(single([["A:1"]], [["B:1"]]))["status"], "disjoint")

    def test_multiple_parents_and_deduplication(self):
        data = manifest([[["u", "v"], ["p"]], [["w"], ["q"]]],
                        [[["x", "v", "u"], ["p"]]], ("clip", "speaker"))
        report = tool.audit(data, True)
        self.assertEqual(report["axes"]["clip"]["shared_sources"], 2)
        self.assertEqual(report["affected"], {"gallery": 1, "test": 1})
        self.assertEqual(report["exclude_gallery_ids"], ["gallery0"])
        self.assertTrue(report["after_known_exclusions"]["can_certify_declared_axes"])

    def test_missing_is_not_shared(self):
        report = tool.audit(single([[None]], [[None]]))
        self.assertEqual(report["status"], "unknown")
        self.assertEqual(report["affected"]["test"], 0)

    def test_known_conflict_with_partial_metadata(self):
        data = single([["y"], ["z"]], [[None, "z"]])
        report = tool.audit(data, True)
        self.assertEqual(report["status"], "overlap")
        self.assertEqual(report["incomplete_ids"], ["test0"])
        self.assertFalse(report["after_known_exclusions"]["can_certify_declared_axes"])

    def test_empty_post_exclusion_gallery(self):
        report = tool.audit(single([["x"]], [["x"]]))
        self.assertFalse(report["after_known_exclusions"]["can_certify_declared_axes"])

    def test_within_gallery_links_survive(self):
        report = tool.audit(single([["x", "y", None], ["y"]], [["x"]]), True)
        self.assertEqual(report["exclude_gallery_ids"], ["gallery0"])
        self.assertTrue(report["after_known_exclusions"]["can_certify_declared_axes"])

    def test_incomplete_gallery_survives(self):
        result = tool.audit(single([["x"], ["y", None]], [["x"]]))
        self.assertFalse(result["after_known_exclusions"]["can_certify_declared_axes"])

    def test_exhaustive_small_split(self):
        # Independent pairwise oracle for all nonempty subsets of three parents.
        choices = [list(c) for n in range(1, 4) for c in itertools.combinations("abc", n)]
        for a, b, c, d in itertools.product(choices, repeat=4):
            data = single([a, b], [c, d])
            expected = ["gallery" + str(i) for i, item in enumerate([a, b])
                        if any(k in c or k in d for k in item)]
            report = tool.audit(data, True)
            self.assertEqual(report["exclude_gallery_ids"], expected)
            data["items"].reverse()
            self.assertEqual(tool.audit(data, True), report)

    def test_invalid_shape(self):
        for bad in (True, 1.0, 0, None, "1"):
            with self.assertRaises(ValueError):
                tool.audit(dict(single([["a"]], [["b"]]), version=bad))
        for bad in ([], ["x", "x"], [" x"], [1], [False], [None, None], ["x\n"], "x"):
            with self.assertRaises(ValueError):
                tool.audit(single([bad], [["b"]]))
        for change in ({"sources": {}}, {"side": "train"}, {"id": "gallery0"},
                       {"sources": {"clip": ["a"]}}, {"answer": "extra"}):
            data = single([["a"]], [["b"]])
            data["items"][-1].update(change)
            with self.assertRaises(ValueError):
                tool.audit(data)
        for data in (single([], [["x"]]), single([["x"]], []),
                     dict(single([["x"]], [["y"]]), axes=["recording", "recording"])):
            with self.assertRaises(ValueError):
                tool.audit(data)

    def test_cli_redaction_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "split.json"
            for origins, code in [(["hidden"], 0), (["source"], 1), ([None], 3)]:
                path.write_text(json.dumps(single([origins], [["source"]])), encoding="utf-8")
                proc = subprocess.run([sys.executable, tool.__file__, str(path)],
                                      text=True, capture_output=True)
                self.assertEqual(proc.returncode, code)
                self.assertNotIn("gallery0", proc.stdout)
                self.assertNotIn('"source"', proc.stdout)
                self.assertNotIn("hidden", proc.stdout)
                self.assertEqual(proc.stderr, "")

    def test_explicit_detail_flag_and_required_axis(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "split.json"
            path.write_text(json.dumps(single([["a"]], [["a"]])), encoding="utf-8")
            for flags, code, visible in [
                (["--d"], 2, False), (["--det"], 2, False), (["--details"], 1, True),
                (["--require-axis", "recording"], 1, False),
                (["--require-axis", "recording", "--require-axis", "speaker"], 2, False)
            ]:
                p = subprocess.run([sys.executable, tool.__file__, str(path), *flags],
                                   capture_output=True, text=True)
                self.assertEqual((p.returncode, "gallery0" in p.stdout), (code, visible))

    def test_missing_literals_are_invalid(self):
        for key in ["NA", "N/A", "UNKNOWN", "Null", "None", "missing", "undefined", "unspecified"]:
            with self.assertRaises(ValueError):
                tool.audit(single([[key]], [["x"]]))

    def test_duplicate_json_key(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "split.json"
            raw = json.dumps(single([["a"]], [["b"]]))
            path.write_text(raw.replace('"recording":', '"recording": ["b"], "recording":'))
            proc = subprocess.run([sys.executable, tool.__file__, str(path)],
                                  text=True, capture_output=True)
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(proc.stdout, "")
            self.assertNotIn(str(path), proc.stderr)


if __name__ == "__main__":
    unittest.main()
