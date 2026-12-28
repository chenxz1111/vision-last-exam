# What does a passing answer require?

Suppose an author knows the exact multiset of target values and is designing a reordering control. All distinct permutations are allowed. A query fixes a slot and a threshold in advance. It returns one bit indicating whether the value in that slot is at most the threshold. Query costs add. An answer may depend on the readings. The goal is to guarantee success for every permitted order.

The two costs below describe this restricted experiment. Do not interpret them as the number of pixels needed to solve a task, adaptive query complexity or evidence of a media shortcut.

## Example

Use the [same input format as scoring](scoring.md). This mode can handle up to ten entries without enumerating permutations.

```python
from solvability import thresholds

plan = thresholds.analyze({"values": [0, 1, 2], "radii": ["0.5"] * 3})
assert plan["exact_queries"] == 4
assert plan["pass_queries"] == 2
assert plan["thresholds_le"] == ["1"]
bits = thresholds.read(plan, ["1", "2", "0"])
assert bits == (0, 1)
assert thresholds.predict(plan, bits) == ["0.5", "2", "0.5"]
```

The cells are {0, 1} and {2}. Test the first and second positions against 1. Cell sizes determine the third membership. The readings for [1, 2, 0] and [0, 2, 1] are identical. The displayed prediction passes both. Exact ordering also requires separating 0 from 1.

## Certificate

Sort the m different target values. Two targets conflict when their closed acceptance intervals are disjoint. A comparison separates targets i and j with i < j only at a cut in the range of gaps i through j−1.

1. If two slots both lack a separating comparison for a conflicting pair, place the two values there and swap them. All readings agree and no answer passes both orders. Thus at least n−1 slots must be tested in that gap range. A collection of k pairwise disjoint ranges requires at least (n−1)k queries.
2. Visit conflicts by increasing right endpoint. Whenever a conflict has no selected cut, take its last possible gap and record its endpoints. All recorded ranges are disjoint. The resulting k cuts hit every conflict. In each cell all acceptance intervals intersect pairwise, so the maximum left endpoint is at most the minimum right endpoint.
3. Apply all k cuts to the same n−1 slots. Infer the last cell by subtraction. Predict the midpoint of each cell's common interval. This uses exactly (n−1)k queries. Setting every radius to zero gives k = m−1 for exact recovery.

The lower bound allows different tests at different slots. Arbitrarily distributing cuts across slots can fail. In the example above, testing slot 1 against 1 and slot 2 against 0 fails to distinguish [0, 1, 2] from [1, 2, 0]. The last slot requires different answers.

## Output

- `exact_queries` and `pass_queries` are the two minimum costs. `positions` counts slots including repeats.
- `thresholds_le` lists cut values. `lower_bound_disjoint_spans` gives incompatible target pairs witnessing the lower bound.
- `groups` lists distinct values in each cell, their total multiplicity, the intersection and one shared prediction. Numbers are exact decimal strings.
- `transcripts` counts distinct readings for the returned design. Other optimal designs can have different counts.

The optional Python simulator `read(plan, order)` assumes a valid permutation of decimal strings from the declared support. It encodes each measured slot's nested comparisons as the zero-based cell index and never checks the final value. `predict(plan, transcript)` uses the plan and these indices only. Both functions expect an unmodified plan from `analyze`.

## Real scorers

A separate mean-error, ranking or label constraint may invalidate the midpoint strategy. Any claimed lower bound requires conservative intervals that contain every passing prediction, accounting for rounding. To claim equality for a real scorer, verify the complete prediction against every allowed order or give a separate proof. Restrictions on the allowed orders also change the swap argument.
