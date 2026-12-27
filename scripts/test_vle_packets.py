"""Synthetic packet-table controls. No media, model or ffprobe installation required."""
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from vle_inputs import AuditError
import vle_packets as check

SPEECH = {"rule": "speech", "balanced": True,
          "windows_48k": [[10, 20], [30, 40], [50, 60], [70, 80]]}
FOLEY = dict(SPEECH, rule="foley", balanced=False)
PACKETS = [(9, 100), (10, 10), (20, 100), (30, 11), (40, 100), (50, 12), (70, 33), (80, 100)]
GROUP = {"file": "private-name.mp4", "labels": [0, 0, 1, 1]}


class PacketTests(unittest.TestCase):
    def test_half_open(self):
        self.assertEqual(check.predict(SPEECH, PACKETS), [0, 0, 1, 1])
        inserted = sorted(PACKETS + [(Fraction(199, 10), 55)])
        self.assertEqual(check.predict(SPEECH, inserted), [1, 0, 0, 1])

    def test_unequal_split(self):
        self.assertEqual(check.predict(FOLEY, PACKETS), [0, 0, 0, 1])

    def test_mean_instead_of_max(self):
        # One large packet among many small ones leaves the first mean low.
        extra = [(11, 50)] + [(t, 1) for t in range(12, 19)]
        self.assertEqual(check.predict(FOLEY, sorted(PACKETS + extra)), [0, 0, 0, 1])

    def test_missing(self):
        for seq in ([], PACKETS[:-2]):
            self.assertIsNone(check.predict(FOLEY, seq))

    def test_tie_within_class(self):
        self.assertIsNone(check.predict(SPEECH, sorted(PACKETS + [(12, 11)])))

    def test_nonunique_optimum(self):
        self.assertIsNone(check.split([Fraction(x, 3) for x in (1, 2, 3)], False))

    def test_abstention_is_failure(self):
        self.assertEqual(check.score(None, [1, 0]),
                         dict(groups=1, items=2, correct=0, exact=0, abstained=1))

    def test_invalid_windows(self):
        for bounds in ([[0, 40], [30, 80]], [[0, 1], [2, 2]], [[False, 2], [2, 3]],
                       [[-1, 2], [4, 5]], [[0, 1], [2, 4], [5, 6]], [[1, 2]]):
            with self.assertRaises(AuditError):
                check.windows(dict(SPEECH, windows_48k=bounds))

    def test_profile(self):
        for bad in (dict(SPEECH, balanced=1), dict(SPEECH, extra=True), dict(FOLEY, balanced=True)):
            with self.assertRaises(AuditError):
                check.windows(bad)

    def test_invalid_labels(self):
        for labels in ([True, 0, 1, 0], [0, 1, 0, 1.0], [0, 0, 0, 1], [0, 1]):
            with self.assertRaisesRegex(AuditError, "labels"):
                check.run(SPEECH, [dict(GROUP, labels=labels)], Path.cwd())

    def test_outside_manifest(self):
        with self.assertRaisesRegex(AuditError, "local media"):
            check.run(SPEECH, [dict(GROUP, file="../elsewhere")], Path.cwd())

    @patch("vle_packets.probe", return_value=PACKETS)
    def test_aggregate_controls(self, probe):
        report = check.run(SPEECH, [GROUP], Path.cwd())
        self.assertNotIn(GROUP["file"], json.dumps(report))
        counts = report["conditions"]
        self.assertEqual(counts["fixed"]["exact"], 1)
        self.assertEqual(counts["reversed"]["correct"], 0)
        for name in ("constant", "removed"):
            self.assertEqual(counts[name]["abstained"], 1)

    @patch("vle_packets.probe", side_effect=[PACKETS, [(t + 1, n) for t, n in PACKETS]])
    def test_shifted_copy(self, probe):
        with self.assertRaisesRegex(AuditError, "repeated"):
            check.run(SPEECH, [GROUP, GROUP], Path.cwd())

    def invoke(self, config, data=None):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "config"
            p.write_text(config)
            args = [str(p)]
            if data is not None:
                manifest = p.with_name("manifest")
                manifest.write_text(data)
                args.append(str(manifest))
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = check.main(args)
            self.assertNotIn(GROUP["file"], out.getvalue() + err.getvalue())
            return code, out.getvalue()

    def test_profile_only(self):
        self.assertEqual(self.invoke(json.dumps(SPEECH)), (0, check.digest(SPEECH) + "\n"))

    def test_private_error(self):
        self.assertEqual(self.invoke(json.dumps(SPEECH), json.dumps([GROUP])), (2, ""))

    def test_duplicate_keys(self):
        raw = json.dumps(SPEECH).replace('{"rule"', '{"rule":"speech","rule"')
        self.assertEqual(self.invoke(raw), (2, ""))

    @patch("vle_packets.probe", side_effect=[PACKETS, subprocess.TimeoutExpired(GROUP["file"], 1)])
    def test_partial_failure(self, probe):
        self.assertEqual(self.invoke(json.dumps(SPEECH), json.dumps([GROUP, GROUP])), (2, ""))

    @patch("vle_packets.binary", return_value="ffprobe")
    @patch("vle_packets.subprocess.run")
    def test_probe(self, run, binary):
        stream = {"time_base": "1/44100", "codec_name": "aac"}
        packet = {"pts": 1, "size": "25"}
        for tracks, packets, valid in [([stream], [packet], True), ([stream] * 2, [packet], False),
                                        ([stream], [packet] * 2, False), ([stream], [], False)]:
            doc = {"packets": packets, "streams": tracks}
            run.return_value = subprocess.CompletedProcess([], 0, json.dumps(doc).encode(), b"")
            if valid:
                self.assertEqual(check.probe(Path(__file__)), [(Fraction(160, 147), 25)])
            else:
                with self.assertRaises(AuditError):
                    check.probe(Path(__file__))


if __name__ == "__main__":
    unittest.main()
