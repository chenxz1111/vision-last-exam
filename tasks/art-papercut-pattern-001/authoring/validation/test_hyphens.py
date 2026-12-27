"""Exercise label separators through the native verifier without embedding answers."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

TASK = Path(__file__).resolve().parents[2]


class HyphenTests(unittest.TestCase):
    def test_label_separators(self):
        gt = json.loads((TASK / "tests/gt.json").read_text(encoding="utf-8"))
        answer = gt["answer"]
        # Removing a boundary may produce an explicitly listed compound.
        extra = runpy.run_path(str(TASK / "tests/evaluate.py")).get("EXTRA_LABELS", {})
        labels = [(key, label) for key, value in answer.items() if isinstance(value, str)
                  for label in [value, *gt["aliases"].get(key, [])] if " " in label]
        self.assertTrue(labels)
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "log"
            env = dict(os.environ, VLE_WORKSPACE_DIR=tmp, VLE_LOG_DIR=str(log),
                       VLE_PYTHON=sys.executable)
            for index, (key, label) in enumerate(labels):
                valid = [" ", "_", "-", "\uff0d", "\u2010", "\u2011"]
                invalid = ["\u2013", "\u2212", "/", ""]
                for sep in valid + invalid + ["suffix"]:
                    with self.subTest(index=index, variant=ascii(sep)):
                        value = (label.replace(" ", "\u2011") + "z"
                                 if sep == "suffix" else label.replace(" ", sep))
                        data = json.dumps({**answer, key: value}, ensure_ascii=False)
                        (Path(tmp) / "answer.json").write_text(data, encoding="utf-8")
                        subprocess.run(["bash", TASK / "tests/test.sh"], check=True, env=env,
                                       stdout=subprocess.DEVNULL, timeout=30)
                        reward = float((log / "reward.txt").read_text(encoding="ascii"))
                        expected = sep in valid
                        if sep == "":
                            vocabulary = [answer[key], *gt["aliases"].get(key, []), *extra.get(key, [])]
                            expected = value in vocabulary
                        self.assertEqual(reward, int(expected))


if __name__ == "__main__":
    unittest.main()
