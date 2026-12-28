"""Collect the optional offline solvability checks in the standard test loop."""

from pathlib import Path
import unittest


def load_tests(loader, tests, pattern):
    package = Path(__file__).resolve().parent / "solvability"
    return loader.discover(str(package / "tests"), top_level_dir=str(package.parent))


if __name__ == "__main__":
    unittest.main()
