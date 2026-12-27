#!/usr/bin/env python3
"""Grade an exact discrete report. No numeric coercion or acceptance of duplicate keys."""

import argparse
import json
import stat
from pathlib import Path


def reject(value):
    raise ValueError(f"Invalid value {value!r}")


def unique_object(items):
    out = {}
    for key, value in items:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


def identical(expected, got):
    if type(got) is not type(expected):
        return False
    if isinstance(expected, dict):
        return expected.keys() == got.keys() and all(
            identical(v, got[k]) for k, v in expected.items()
        )
    return got == expected


def main():
    p = argparse.ArgumentParser()
    for key in ("gt", "pred", "reward", "report"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    gt = json.loads(args.gt.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    try:
        if not stat.S_ISREG(args.pred.lstat().st_mode):
            raise ValueError("answer must be a regular file")
        with args.pred.open("rb") as f:
            data = f.read(16385)
        if len(data) > 16384:
            raise ValueError("oversize")
        answer = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=unique_object,
            parse_constant=reject,
            parse_float=reject,
        )
        good = identical(gt, answer)
        reason = "exact match" if good else "incorrect answer or schema"
    except (OSError, ValueError, RecursionError):
        good, reason = False, "missing or invalid JSON"
    args.reward.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.reward.write_text(f"{int(good)}\n", encoding="utf-8")
    report = json.dumps({"reward": int(good), "reason": reason}) + "\n"
    args.report.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
