# Comparing source identities across a fixed split

Use this optional, offline check before reporting transfer to held-out material. It tests a curator's manifest. It never opens a task, reads media, runs a solver, looks up a provider or changes a split. For correspondence after a task reorder see [the separate identity check](AUDIT_ASSET_IDENTITY.md).

## Example

In this synthetic control, one test sample contains a patch from the first gallery recording. Its session is partly unknown.

```json
{
  "version": 1,
  "axes": ["recording", "session"],
  "items": [
    {"id":"g1","side":"gallery","sources":{"recording":["set:a"],"session":["room:1"]}},
    {"id":"g2","side":"gallery","sources":{"recording":["set:b"],"session":["room:2"]}},
    {"id":"t1","side":"test","sources":{"recording":["set:c","set:a"],"session":["room:3",null]}}
  ]
}
```

Save the example as `split.json` and run from the repository root.

```sh
python3 -B scripts/audit_source_splits.py split.json --require-axis recording --require-axis session
python3 -B scripts/test_audit_source_splits.py
```

The first command exits 1. One row on each side shares a recording. Removing g1 would leave one gallery row, but the missing session still prevents a complete check. Only the separate `--details` flag prints row IDs. Keep private manifests and detailed results local. Even an aggregate report for a small set can be sensitive.

## Manifest contract

- Freeze the axes independently of the data. Repeat `--require-axis NAME` for each mandatory axis. The checker always tests every declared axis. It cannot infer an omitted dependency.
- Each side needs at least one item. Include every example used for fitting or calibration on the gallery side. Use a separate comparison for any other boundary of interest.
- Row IDs are unique. An item's sources map must cover exactly the declared axes. Supply one nonempty array of distinct IDs per axis. List all active parents, including inserted patches. For a complete replacement list only what remains in the signal. Flatten derivations to common ancestors when needed.
- Use JSON `null` for missing information, e.g. `[null]` or `["set:1", null]`. Include it once for any number of missing parents. The strings null, none, unknown, n/a, na, missing, undefined and unspecified are reserved as source values regardless of case. Duplicate object keys, extra fields and repeated IDs within one array are invalid.
- IDs and axes match `[A-Za-z0-9][A-Za-z0-9._:/+-]*`. Comparison is case sensitive within each axis. Use a consistent provider prefix and the provider's original ID case, or assign opaque tokens jointly across both sides. Reconcile aliases before exporting. Equal dates, upload IDs and capture sessions describe different claims. Never assign unique placeholder sessions per file.
- Use a local JSON file in UTF-8 from a trusted curator. No labels are needed.

## Reading the report

| Exit | Result | Meaning |
| --- | --- | --- |
| 0 | disjoint | All declared keys are complete and none cross the boundary. |
| 1 | overlap | At least one shared key, even when other keys are unknown. |
| 2 | invalid | Input, invocation or required axis failed validation. |
| 3 | unknown | Incomplete information with no witnessed overlap. |

Shared source counts are per axis. Affected and incomplete row counts can overlap. The top-level counts deduplicate rows across axes. With all test items fixed, each gallery item incident to a known cross-split match must be excluded to eliminate that match. Removing their union suffices for known matches. The report evaluates what would remain, including unknowns and an empty gallery. It performs no deletion. It makes no claim about unused connections within one side, undocumented relationships, independent sampling, class coverage or model behavior. Recheck provenance and rerun the evaluation before drawing a transfer conclusion.
