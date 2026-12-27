"""Check AAC packet-size rules on local author controls. Print aggregate counts only."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from vle_inputs import AuditError, checksum, regular
from vle_shortcuts import read, strict_json
from vle_variants import binary


def require(ok, message):
    if not ok:
        raise AuditError(message)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def windows(profile):
    require(isinstance(profile, dict) and set(profile) == {"rule", "windows_48k", "balanced"},
            "expected rule, windows_48k and balanced")
    speech = profile["rule"] == "speech"
    require(profile["rule"] in ("speech", "foley") and profile["balanced"] is speech,
            "declare balanced=true for speech or balanced=false for Foley")
    bounds = profile["windows_48k"]
    require(isinstance(bounds, list) and 2 <= len(bounds) <= 256, "expected 2 to 256 windows")
    require(not speech or len(bounds) % 2 == 0, "speech needs an even window count")
    end = 0
    for pair in bounds:
        require(isinstance(pair, list) and len(pair) == 2 and all(type(t) is int for t in pair)
                and end <= pair[0] < pair[1], "expected ordered, disjoint integer tick windows")
        end = pair[1]
    return bounds


def probe(path):
    command = [binary("ffprobe"), "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
               "-select_streams", "a", "-show_packets", "-show_streams", "-show_entries",
               "packet=pts,size:stream=time_base,codec_name", "-of", "json", regular(path).resolve()]
    raw = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=90)
    require(raw.returncode == 0 and not raw.stderr, "unable to read local media")
    info = json.loads(raw.stdout)
    streams = info.get("streams", [])
    require(len(streams) == 1 and streams[0]["codec_name"] == "aac", "expected one AAC stream")
    scale = Fraction(streams[0]["time_base"]) * 48000
    packets = [(int(p["pts"]) * scale, int(p["size"])) for p in info.get("packets", [])]
    require(scale > 0 and packets and all(size > 0 for _, size in packets)
            and all(a[0] < b[0] for a, b in zip(packets, packets[1:])), "invalid packet table")
    return packets


def split(values, speech):
    if len(set(values)) != len(values):
        return None
    ordered = sorted(values)
    if speech:
        return ordered[len(values) // 2]
    # Minimizing within-group SSE maximizes sum(group_sum**2 / group_count).
    # Keep means and objectives rational so a tied optimum remains a tie.
    total, left = sum(ordered), Fraction(0)
    scores = []
    for k, value in enumerate(ordered[:-1], 1):
        left += value
        scores.append(left**2 / k + (total - left)**2 / (len(ordered) - k))
    best = max(scores)
    return ordered[1 + scores.index(best)] if scores.count(best) == 1 else None


def predict(profile, packets):
    speech = profile["rule"] == "speech"
    values = []
    i = 0
    for start, stop in windows(profile):
        sizes = []
        while i < len(packets) and packets[i][0] < stop:
            pts, size = packets[i]
            if pts >= start:
                sizes.append(size)
            i += 1
        if not sizes:
            return None
        values.append(max(sizes) if speech else Fraction(sum(sizes), len(sizes)))
    cut = split(values, speech)
    return None if cut is None else [int(value >= cut) for value in values]


def score(guess, labels):
    hits = 0 if guess is None else sum(x == y for x, y in zip(guess, labels, strict=True))
    return Counter(groups=1, items=len(labels), abstained=int(guess is None),
                   correct=hits, exact=int(hits == len(labels)))


def run(profile, manifest, root):
    n = len(windows(profile))
    require(isinstance(manifest, list) and manifest, "expected a nonempty group list")
    seen = set()
    counts = {}
    for group in manifest:
        require(isinstance(group, dict) and set(group) == {"file", "labels"}, "invalid group")
        labels, name = group["labels"], group["file"]
        require(isinstance(labels, list) and len(labels) == n
                and all(type(v) is int and v in (0, 1) for v in labels)
                and (not profile["balanced"] or sum(labels) * 2 == n), "invalid labels or balance")
        require(isinstance(name, str) and name and not Path(name).is_absolute()
                and (root / name).resolve().is_relative_to(root.resolve()), "expected local media")
        packets = probe(root / name)
        # Treat copies and remuxes as paired runs even if their PTS origins differ.
        key = digest([(str(pts - packets[0][0]), size) for pts, size in packets])
        require(key not in seen, "repeated packet sequence, run paired controls separately")
        seen.add(key)
        fixed = predict(profile, packets)
        reverse = None if fixed is None else [1 - v for v in fixed]
        constant = predict(profile, [(pts, 300) for pts, _ in packets])
        for arm, guess in (("fixed", fixed), ("reversed", reverse), ("constant", constant),
                           ("removed", predict(profile, []))):
            counts.setdefault(arm, Counter()).update(score(guess, labels))
    return {"schema": 1, "rule": profile["rule"], "config_sha256": digest(profile),
            "checker_sha256": checksum(Path(__file__)), "conditions": counts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="public rule and windows")
    parser.add_argument("manifest", type=Path, nargs="?", help="private file and label groups")
    args = parser.parse_args(argv)
    try:
        profile = strict_json(read(args.profile))
        windows(profile)
        if args.manifest is None:
            print(digest(profile))
        else:
            data = strict_json(read(args.manifest))
            result = run(profile, data, args.manifest.parent)
            print(json.dumps(result, sort_keys=True, indent=2))
    except (AuditError, OSError, ValueError, TypeError, KeyError, AttributeError, ArithmeticError,
            RecursionError, subprocess.SubprocessError):
        # Never echo private paths, labels or probe diagnostics.
        print("Incomplete check. Verify profile, manifest, AAC input and ffprobe.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
