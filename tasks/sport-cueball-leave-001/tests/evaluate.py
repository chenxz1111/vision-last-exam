#!/usr/bin/env python3
"""Deterministic verifier for sport-cueball-leave-001."""
import argparse
import json
import sys
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from math import isqrt, lcm
from pathlib import Path

SHOT_KEYS = [str(i) for i in range(1, 9)]


def parse_point(raw) -> tuple[Decimal, Decimal] | None:
    if not isinstance(raw, list) or len(raw) != 2:
        return None
    # Only JSON number tokens go through the two Decimal parsers.
    if not all(isinstance(v, Decimal) and v.is_finite() and 0 <= v <= 1 for v in raw):
        return None
    return raw[0], raw[1]


def shot_distances(parsed, gt_shots):
    # Retain small offsets when squaring, even for long coordinate literals.
    digits = max(len(v.as_tuple().digits) for point in parsed.values() for v in point)
    with localcontext() as ctx:
        # Bound the cost of square roots for unusually long submissions.
        ctx.prec = max(ctx.prec, min(2 * digits + 10, 1024))
        distances = {}
        for k in SHOT_KEYS:
            px, py = parsed[k]
            gx, gy = gt_shots[k]
            dx, dy = px - gx, py - gy
            distances[k] = (dx * dx + dy * dy).sqrt()
        return distances, sum(distances.values()) / len(distances)


def within_thresholds(parsed, gt_shots, mean_thresh, max_thresh):
    """Compare integer squared errors and enclose the sum by integer square roots."""
    # All 16 reference coordinates exceed the maximum error, so no number
    # arbitrarily close to 0 can be eligible. Check this before expanding a
    # scientific-notation coordinate into its integer ratio.
    pairs = [(x, y) for key in gt_shots for x, y in zip(parsed[key], gt_shots[key])]
    if any(x < y - max_thresh or x > y + max_thresh for x, y in pairs):
        return False

    deltas = [Fraction(x) - Fraction(y) for x, y in pairs]
    cap = Fraction(max_thresh)
    total = Fraction(mean_thresh) * len(gt_shots)
    scale = lcm(cap.denominator, total.denominator, *(q.denominator for q in deltas))
    offsets = [q.numerator * (scale // q.denominator) for q in deltas]
    squared = [x*x + y*y for x, y in zip(offsets[::2], offsets[1::2])]
    if max(squared) > int(cap * scale) ** 2:
        return False

    # A non-square contributes strictly between floor and floor+1.
    # Perfect squares include every possible exact tie: the positive
    # irrational terms in a sum of square roots cannot cancel.
    limit = int(total * scale)
    bits = 0
    while True:
        lo = count = 0
        for d in squared:
            q = d << (2 * bits)
            root = isqrt(q)
            lo += root
            count += root * root != q
        if lo + count <= limit << bits:
            return True
        if lo >= limit << bits:
            return False
        bits = max(32, 2 * bits)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--reward", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    gt_data = json.loads(args.gt.read_text(encoding="utf-8"), parse_float=Decimal)
    gt_shots = gt_data["shots"]
    scoring = gt_data.get("scoring", {})
    mean_thresh = scoring.get("mean_dist_threshold", Decimal("0.08"))
    max_thresh = scoring.get("max_dist_threshold", Decimal("0.15"))
    d_tol = float(scoring.get("d_tol", 0.20))

    report = {
        "task": "vle/sport-cueball-leave-001",
        "gt_shots": {k: list(map(float, gt_shots[k])) for k in SHOT_KEYS},
        "pred_shots": None,
        "valid_format": False,
        "per_shot_dist": None,
        "per_shot_score": None,
        "mean_dist": None,
        "max_dist": None,
        "continuous_score": 0.0,
        "pass_thresholds": {
            "mean_dist_lte": float(mean_thresh),
            "max_dist_lte": float(max_thresh),
        },
        "reward": 0,
        "error": None,
    }

    if not args.pred.exists():
        report["error"] = f"prediction file not found: {args.pred}"
    else:
        try:
            pred_data = json.loads(
                args.pred.read_text(encoding="utf-8"), parse_float=Decimal, parse_int=Decimal
            )
        except (OSError, ValueError, InvalidOperation, RecursionError) as e:
            pred_data = None
            report["error"] = f"invalid JSON: {e}"

        if isinstance(pred_data, dict) and isinstance(pred_data.get("shots"), dict):
            raw_shots = pred_data["shots"]
            if set(raw_shots.keys()) == set(SHOT_KEYS):
                parsed = {k: parse_point(raw_shots[k]) for k in SHOT_KEYS}
                if all(parsed[k] is not None for k in SHOT_KEYS):
                    report["valid_format"] = True
                    distances, mean_dist = shot_distances(parsed, gt_shots)
                    max_dist = max(distances.values())
                    passed = within_thresholds(parsed, gt_shots, mean_thresh, max_thresh)

                    # Only the diagnostics use binary floats and display rounding.
                    report["pred_shots"] = {k: list(map(float, parsed[k])) for k in SHOT_KEYS}
                    per_score = {
                        k: round(max(0.0, 1.0 - float(d) / d_tol), 6)
                        for k, d in distances.items()
                    }
                    cont_score = sum(per_score.values()) / len(per_score)
                    report["per_shot_dist"] = {k: round(float(d), 6) for k, d in distances.items()}
                    report["per_shot_score"] = per_score
                    report["mean_dist"] = float(mean_dist)
                    report["max_dist"] = float(max_dist)
                    report["continuous_score"] = round(cont_score, 6)
                    report["reward"] = 1 if passed else 0
                else:
                    bad = [k for k in SHOT_KEYS if parsed[k] is None]
                    report["error"] = f"invalid [x, y] coordinates for shots: {bad}; each must be finite floats in [0.0, 1.0]"
            else:
                report["error"] = f"expected exact shot keys '1'..'8', got {sorted(raw_shots.keys())}"
        elif report["error"] is None:
            report["error"] = "JSON must be an object containing a 'shots' mapping with keys '1'..'8'"

    args.reward.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.reward.write_text(f"{report['reward']}\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
