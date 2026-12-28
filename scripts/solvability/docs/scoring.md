# Selecting mutually exclusive numerical reorderings

Use this module to design a control where the same fixed answer cannot pass two different orders. It also produces a concrete answer that passes the greatest possible number of orders under the declared interval rule.

## Example

Run with Python 3.10 or later from the `scripts/` directory.

```python
from solvability.scoring import analyze

result = analyze({"values": [0, 1, 2], "radii": ["0.5"] * 3})
print(result["overlap_pairs"])            # 6 out of 15 unordered pairs
print(result["max_shared"])               # 2
print(result["max_separated"])            # 3
for i in result["separated_order_ids"]:
    print(result["orders"][i])
```

The intervals for 0 and 1 touch at 0.5. The intervals for 1 and 2 touch at 1.5. These two events require different answers at the same coordinate. They do not justify grouping all three values together.

## Model and data contract

Supply a JSON object containing exactly `values` and `radii`, parallel arrays with 1 to 10 entries. The radius travels with its value. Repeated values require identical radii. A proposed answer passes an order if at every coordinate its absolute difference from the target is at most the assigned nonnegative radius. This is a product of closed intervals in continuous answer space.

Use integers or fixed-point strings such as `"-0.25"` and `"7"`. Each number can contain up to 64 ASCII digits. Strings may have a leading sign and require digits on both sides of any decimal point. The API rejects JSON floating-point values, booleans, exponent notation, whitespace, unknown keys and inconsistent radii. Internally the solver scales all quantities to integers and computes each witness midpoint exactly.

| Field | Meaning |
| --- | --- |
| `orders`, `order_count` | All distinct numeric permutations, sorted lexicographically by numeric value, and their count. Each row contains normalized decimal strings. |
| `original_order_id` | Zero-based index of the supplied row in `orders`. |
| `overlap_pairs` | Number of unordered pairs of distinct orders admitting some common passing answer. The answer may vary by pair. |
| `max_shared`, `shared_order_ids`, `shared_answer` | Largest number of orders passed by one fixed answer, their indices and one answer as exact decimal strings. |
| `max_separated`, `separated_order_ids` | Largest number of pairwise score-disjoint orders and one such list of indices. |

Both returned index lists include the original order. Indices always address `orders`. Import the module using `from solvability.scoring import analyze`. Invalid instances raise `ValueError`. The solver raises `LimitExceeded`, a subclass of `ValueError`, if there are over 720 distinct orders, if either search exceeds 50,000 visits, or if a residual independent-set search could exceed 180 levels. Such refusals give no conclusion about feasibility. No approximate solution is silently returned.

## Why the witnesses succeed

Permuting positions preserves all overlap relations and transports any chosen order to the input order. Thus either optimum can be sought among families containing the input. For common answers, every intersection of closed intervals contains its largest left endpoint. The solver enumerates these possibilities per position and retains only inclusion-maximal sets of admitted values there. Intersecting the corresponding order sets over the positions recovers a largest family. Its witness uses the midpoint of the shared interval in each coordinate.

Form an undirected graph on orders by joining two orders when all corresponding intervals intersect. A family passes under one answer exactly when its vertices form a clique, since pairwise intersecting intervals on the line have a common point. Every independent set is a mutually exclusive control set.

In any connected component of size C, coordinate permutations preserving that component act transitively. Every order can be mapped to every other order inside it, and a graph automorphism maps a connected component onto the component of its image. A maximum clique of size K lies in a single component and has an image in every component. If an independent set has size S there, its expected intersection size with a uniformly translated clique within that component is SK/C. This cannot exceed one. A greedy solution reaching floor(C/K) is therefore exact.

If that certificate falls short, the solver fixes the input order, removes its neighbors and coalesces equal closed neighborhoods in the residual graph. Two vertices with identical closed neighborhoods are adjacent and interchangeable. For the remaining search, a partition into cliques bounds the number of additional independent vertices. Each branch selects the last vertex of a prefix and removes its neighbors. Earlier prefixes cover the branches that skip it. The solver prunes a prefix only when its bound cannot improve the incumbent. A coordinate permutation transports the optimum to every other component.

The averaging bound can be strict. Values `[0,1,2,2,4]` with radii `[0,0,2,2,0]` have 60 orders and a maximum shared family of 4. Their maximum separated family has 12 members, even though the averaging bound permits 15. This case exercises the exact fallback.

## Applying the result

For a scorer with further restrictions, first establish that its accepted answers lie inside these intervals. Then the common-answer count is an upper bound, and a mutually exclusive subset stays exclusive under the stricter rule. Establishing tightness needs additional witnesses under the actual scorer. Rounding, mean-error gates, admissible answer formats, temporal constraints and the physical validity of reordered inputs all require separate checks. No hidden label, image or media file is read by the module.

From `scripts/`, run the tests with `python -B -m unittest discover -s solvability/tests -p test_scoring.py`. They check endpoint ties, duplicate values, exact decimals, the strict bound above, rejections and 120 seeded cases against exhaustive subset enumeration.
