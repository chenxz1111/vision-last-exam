# Comparing reordered predictions with repeat runs

If a classifier changes its answer after the images move, how often would it have changed its answer on a second run with the original order? This optional diagnostic compares both rates using saved predictions for one categorical task at a time.

It runs locally with Python 3.10+ and the standard library. It does not open media, execute task code, grade answers or contact providers. To check a change in the mapping between assets and reference answers across Git revisions, use [the asset identity audit](AUDIT_ASSET_IDENTITY.md).

## Example

A solver always answers red in slot one and blue in slot two. The source IDs are stable across layouts. Both runs for each layout were collected separately.

```sh
python3 -B scripts/audit_reordered_predictions.py <<'JSON'
{
  "wave_a": [
    {"order": ["u", "v"], "predictions": ["red", "blue"]},
    {"order": ["v", "u"], "predictions": ["red", "blue"]}
  ],
  "wave_b": [
    {"order": ["v", "u"], "predictions": ["red", "blue"]},
    {"order": ["u", "v"], "predictions": ["red", "blue"]}
  ]
}
JSON
```

The example gives 0 differences in 4 same-order comparisons and 4 in 4 different-order comparisons. The excess is 1. If each color follows its original source, both rates are zero. A constant predictor also gives two zeros.

## Collect a paired run

1. Choose distinct orders of the same sources. Keep the instructions, reference gallery, labels, tool access and solver configuration fixed. Verify the source mapping separately, for example by comparing the original and displayed files by content.
2. Run each layout once in each of two independently randomized waves, in fresh contexts without feedback. Log failures separately. Decide how to handle missing data before collecting predictions. Never fill a missing run by copying the other run.
3. In each sheet, list the original source IDs and predictions in displayed order. Use stable IDs such as private content identifiers, not the new slot names. Export one final string label per source after task-specific format checks. Do not include the answer key.
4. Keep inputs private. Run `python3 -B scripts/audit_reordered_predictions.py < local.json`. A successful run prints aggregate JSON and exits 0. A malformed panel exits 2. Keep small or targeted comparisons private too.

Both waves must contain the same 2–512 distinct layouts, possibly in different row order. Every layout must contain exactly the same 2–4,096 unique source IDs. Each ID and label must be a nonempty printable string without surrounding whitespace. Comparison uses exact Unicode code points, without normalization. Use only the fields shown above. Duplicate keys are rejected. The input must be one UTF-8 JSON object of at most 2 MiB.

## Interpret the output

The script pairs layouts by the entire ordered list of source IDs and realigns labels by source. With k layouts and n sources, `same_order` counts disagreements over k × n comparisons. `different_order` uses all k × (k − 1) × n remaining cross-wave comparisons. The two rates reuse the same submissions. Do not treat these comparisons as independent observations.

`excess_disagreement` is the different-order rate minus the same-order rate. Negative values can occur with noisy repeats. A positive estimate alone cannot establish which visual or nonvisual cue mattered. The tool cannot verify the declared source IDs, independence of runs, layout balance, label validity or answer accuracy. Use the task verifier separately.

For up to nine layouts, `permutation_tail` counts all reassignments of the whole source-aligned second-wave sheets with an excess at least as large as observed, including ties. Divide `at_least_observed` by `permutations` for a one-sided reference under exchangeability of those sheets conditional on the first wave. This assumption can fail if run settings or context change. For larger designs the tail is null. All layouts still contribute to both rates.

Run the synthetic tests with `python3 -B scripts/test_audit_reordered_predictions.py`.
