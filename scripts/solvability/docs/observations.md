# Identifying feasible histories with a fixed set of readings

Use `solvability.observations.analyze(payload)` to count all histories represented by independent finite relations and find the smallest set of observations that distinguishes every pair. Select the readings before the unknown history is revealed. Each named probe costs one and returns the exact values of every position it covers. Overlapping probes and probes spanning several factors are supported.

## Example

Two independent events can each have either of two outcomes. The first event determines both `a` and `b`. The second determines `c`. One camera can observe two outcomes together.

```python
from solvability.observations import analyze

payload = {
    "factors": [
        {"positions": ["a", "b"], "worlds": [[1, 0], [0, 1]]},
        {"positions": ["c"], "worlds": [[0], [1]]},
    ],
    "probes": {"camera": ["a", "c"], "side": ["b"]},
}
result = analyze(payload)
```

```json
{
  "world_count": 4,
  "projections": {"a": [1, 0], "b": [0, 1], "c": [0, 1]},
  "ambiguous_positions": ["a", "b", "c"],
  "collision": null,
  "min_probes": 1,
  "optimal_count": 1,
  "witness": ["camera"],
  "mandatory": ["camera"]
}
```

Omitting `probes` supplies an individual probe for each position. This changes the minimum to two. Either `a` or `b` can accompany the mandatory `c`. Supplying only `{"side": ["b"]}` makes identification impossible because neither outcome of `c` changes that reading.

## Contract

- The input object contains `factors` and optionally `probes`. Each factor contains exactly two arrays, `positions` and `worlds`. Both must be nonempty. Each world is an array in position order, with one value per position. A factor with no feasible rows needs a separate consistency diagnosis and is rejected. An empty list of factors represents one empty history.
- Each position has a globally unique, nonempty string name. Every row in each factor must be independently combinable with **every** row in all other factors. Combine dependent columns in the same relation. An incomplete enumeration or an invalid independence assumption can change the result. The module cannot infer either condition from a list of rows.
- Values can be JSON null, booleans, integers or strings. Type matters. `false`, `0` and `"0"` are distinct. Floats and compound values are rejected. Encode coordinates or labels reversibly before analysis. Duplicate rows collapse within a factor. Projection arrays list distinct values in first-occurrence order.
- The optional `probes` object maps each nonempty string name to an array of distinct declared positions. Empty arrays never help. An empty object supplies no probes. Probe names identify distinct choices even if their fields agree.
- `world_count` is the exact product of the distinct local row counts. `ambiguous_positions` lists positions with at least two projected values. Neither statistic says whether a downstream question about the histories has a unique answer.
- `min_probes` is the minimum number of named probes and `optimal_count` counts unordered sets attaining that minimum. `witness` gives one such set and `mandatory` gives their intersection. A probe required by all minimum plans may be absent from a larger identifying set. For one world the empty plan is uniquely optimal. Counts are Python integers. Preserve large integers when transporting JSON to other languages.
- If identification is impossible, `min_probes` and `witness` are null, `optimal_count` is zero, and `mandatory` is empty. The `collision` object provides a zero-based `factor` index and distinct `left` and `right` rows with equal readings under every offered probe. Extending both with the same choices in all other factors gives a global counterexample. In all other cases `collision` is null.

## Why the result is exact

For each pair of distinct rows in one factor, collect the probe names that observe at least one differing position. A successful plan must contain some name in this set. Holding all other factors fixed proves necessity. Conversely, two distinct global histories differ in at least one factor. Hitting every local constraint distinguishes that pair because probe readings retain every reported field. An empty constraint gives a direct collision. This argument depends on the exact reading model. It does not cover noisy readings, aggregates such as sums, weighted costs or adaptive follow-ups.

The solver discards duplicate constraints and separates disconnected components of the probe–constraint graph. Costs add, counts multiply and mandatory sets unite across components. Probes with identical coverage are interchangeable. A minimum plan uses at most one member of each such group. The solver keeps the group size when counting choices and contributes an individually required probe only for a singleton group chosen in every optimum.

Within a component the dynamic program processes groups in a fixed order. For each subset of constraints already covered it retains the cheapest partial cost, its number of realizations, one witness and their intersection. A more expensive prefix covering that same subset cannot yield an optimum because the available suffix is identical. Ties add multiplicities and intersect mandatory sets. Include and exclude branches enumerate disjoint choices. If a remaining constraint lacks any available probe, the solver drops that branch. The method never materializes the global Cartesian product. Its worst-case state space remains exponential.

## Reproducibility and refusal limits

Run `python -B -m unittest discover -s solvability/tests -p test_observations.py` from the `scripts/` directory. The tests include 350 seeded instances checked against direct enumeration of the global histories and every probe subset up to the minimum, a product with 2⁶⁰⁰ histories, duplicated rows, inaccessible fields and resource refusals.

Invalid input raises `ValueError`. A resource refusal raises `solvability.observations.LimitExceeded`, a subclass of `ValueError`. Handle this as **no result**. A returned collision always has an explicit witness.

| Quantity | Limit |
|---|---:|
| Factors, positions, probes, each separately | 4,096 |
| Characters per name, characters per string value | 256, 1,024 |
| Bits of an integer value's magnitude, bits of world count | 256, 13,000 |
| Input cells before deduplication, total probe memberships, separately | 200,000 |
| Local row pairs times local width, accumulated across factors | 2,000,000 |
| Distinct pair constraints, total memberships in those constraints | 8,192, 300,000 |
| States per DP layer, cumulative states processed | 20,000, 300,000 |

These caps bound work inside the solver. File parsing and transport have their own resource requirements. A counterexample can terminate the comparison phase early.
