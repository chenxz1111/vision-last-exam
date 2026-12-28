"""End-to-end CLI checks using only synthetic input."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = next(p for p in Path(__file__).resolve().parents if (p / "solvability/__main__.py").is_file())


class CommandTests(unittest.TestCase):
    def invoke(self, mode, data, source="-"):
        return subprocess.run([sys.executable, "-B", "-m", "solvability", mode,
                               source, "--compact"], cwd=ROOT, input=data, capture_output=True,
                              timeout=15)

    def test_all_modes(self):
        for mode, data, key, expected in [
            ("observations", b'{"factors":[{"positions":["x"],"worlds":[[1],[2]]}]}',
             "min_probes", 1),
            ("scoring", b'{"values":[0,1,2],"radii":["0.5","0.5","0.5"]}', "max_shared", 2),
            ("thresholds", b'{"values":[0,1,2],"radii":["0.5","0.5","0.5"]}', "pass_queries", 2),
        ]:
            result = self.invoke(mode, data)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)[key], expected)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "example.json"
            f.write_bytes(b'{"factors":[]}')
            self.assertEqual(json.loads(self.invoke("observations", b"", str(f)).stdout)["world_count"], 1)
            self.assertEqual(f.read_bytes(), b'{"factors":[]}')

    def test_rejects(self):
        for data in (b"", b'{"factors":[],"factors":[]}', b'{"factors":[],"\\u0066actors":[]}',
                     b'{"factors":[],"extra":false}', b'{"factors":[NaN]}', b'{"factors":[1.2]}',
                     b"\xff", b"[" * 3000, b" " * (4 * 1024 * 1024 + 1)):
            proc = self.invoke("observations", data)
            self.assertEqual(proc.returncode, 2)
            self.assertFalse(proc.stdout)
            self.assertNotIn(b"Traceback", proc.stderr)
