#!/usr/bin/env python3
"""Check declared origins across a fixed gallery/test boundary, offline."""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

EXIT = {"disjoint": 0, "overlap": 1, "unknown": 3}
SIDES = ("gallery", "test")


def require(condition):
    if not condition:
        raise ValueError("invalid split manifest")


def unique_keys(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs))
    return obj


def read_manifest(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)


def identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/+-]*", value)


def valid_source(value):
    if value is None:
        return True
    return identifier(value) and value.lower() not in {
        "null", "none", "unknown", "n/a", "na", "missing", "undefined", "unspecified"
    }


def validate(data, required_axes=()):
    require(isinstance(data, dict) and set(data) == {"version", "axes", "items"})
    require(type(data["version"]) is int and data["version"] == 1)
    axes = data["axes"]
    require(isinstance(axes, list) and axes and all(map(identifier, axes)))
    require(len(set(axes)) == len(axes))
    require(set(required_axes).issubset(axes))
    require(isinstance(data["items"], list))
    seen = set()
    sides = set()
    for row in data["items"]:
        require(isinstance(row, dict) and set(row) == {"id", "side", "sources"})
        name = row["id"]
        require(identifier(name) and name not in seen)
        seen.add(name)
        require(row["side"] in SIDES)
        sides.add(row["side"])
        require(isinstance(row["sources"], dict) and set(row["sources"]) == set(axes))
        for values in row["sources"].values():
            require(isinstance(values, list) and values)
            require(all(map(valid_source, values)))
            require(len(set(values)) == len(values))
    require(sides == set(SIDES))


def audit(data, details=False, required_axes=()):
    validate(data, required_axes)
    counts = {s: sum(row["side"] == s for row in data["items"]) for s in SIDES}
    hit = {s: set() for s in SIDES}
    missing = {s: set() for s in SIDES}
    summary = {}
    for axis in sorted(data["axes"]):
        index = {s: defaultdict(set) for s in SIDES}
        gaps = {s: set() for s in SIDES}
        for row in data["items"]:
            side = row["side"]
            for key in row["sources"][axis]:
                if key is None:
                    gaps[side].add(row["id"])
                else:
                    index[side][key].add(row["id"])

        shared = index["gallery"].keys() & index["test"].keys()
        record = {"shared_sources": len(shared)}
        for side in SIDES:
            affected = set()
            for key in shared:
                affected.update(index[side][key])
            hit[side].update(affected)
            missing[side].update(gaps[side])
            record[side] = {"affected": len(affected), "incomplete": len(gaps[side])}
        summary[axis] = record

    status = "disjoint"
    if any(missing.values()):
        status = "unknown"
    if hit["test"]:
        status = "overlap"
    result = {
        "status": status,
        "items": counts,
        "affected": {s: len(hit[s]) for s in SIDES},
        "incomplete": {s: len(missing[s]) for s in SIDES},
        "axes": summary,
    }
    # With the test set fixed, every incident gallery item must go.
    # Re-evaluate missing metadata after exclusions, even if no edges remain.
    remaining = counts["gallery"] - len(hit["gallery"])
    result["after_known_exclusions"] = {
        "remaining_gallery": remaining,
        "can_certify_declared_axes": bool(
            remaining and not missing["test"] and not (missing["gallery"] - hit["gallery"])
        ),
    }
    if details:
        result["exclude_gallery_ids"] = sorted(hit["gallery"])
        result["affected_test_ids"] = sorted(hit["test"])
        result["incomplete_ids"] = sorted(missing["test"] | missing["gallery"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--details", action="store_true", help="include private row IDs")
    parser.add_argument("--require-axis", action="append", default=[], metavar="NAME",
                        help="reject manifests missing this predeclared axis (repeatable)")
    args = parser.parse_args()
    try:
        result = audit(read_manifest(args.manifest), args.details, args.require_axis)
    except (OSError, ValueError, RecursionError):
        print("Invalid or unreadable source split manifest.", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, indent=2))
    return EXIT[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
