# Offline checks for solvability and scoring controls

A reviewer can use these three checks while designing an experiment. Each takes a small, explicit model. The program never reads task directories, infers constraints from media, calls a model or changes a verifier.

| Review question | Command | Evidence |
| --- | --- | --- |
| Which extra readings would identify the whole history? | [observations](docs/observations.md) | Exact count, values at each position, smallest fixed set of probes or an indistinguishable pair |
| Can the same prediction pass two reordered controls? | [scoring](docs/scoring.md) | A largest set covered by one prediction and a largest set with mutually exclusive scores |
| Would passing require resolving every numerical difference? | [thresholds](docs/thresholds.md) | Optimal non-adaptive comparisons for exact ordering and for passing, with a lower-bound witness |

## Quick start

Use Python 3.10 or newer with the standard library. Run the following from the `scripts/` directory. Run `python3 test_solvability.py` there to execute the synthetic tests.

```sh
python3 -m solvability observations - <<'JSON'
{"factors":[{"positions":["a","b"],"worlds":[[1,0],[0,1]]}]}
JSON
python3 -m solvability scoring - <<'JSON'
{"values":[0,1,2],"radii":["0.5","0.5","0.5"]}
JSON
python3 -m solvability thresholds - <<'JSON'
{"values":[0,1,2],"radii":["0.5","0.5","0.5"]}
JSON
```

The first example has two histories. Either position alone distinguishes them. The second has six possible orders. One answer passes two, and a reviewer can keep three mutually exclusive orders. In the third, a passing answer requires two fixed binary comparisons while full recovery takes four.

Supply a filename in place of `-` to read a local file. Output is JSON on stdout. Use `--compact` for a single line. The CLI rejects inputs over 4 MiB, duplicate JSON keys, JSON floating-point literals and non-finite constants. Use quoted decimals for numerical models. Invalid input or a search budget refusal exits with status 2 and no result. A successful calculation can still show that the proposed probes do not suffice.

## Interpretation

First state the observable facts and why the enumerated alternatives are exhaustive. For a request to list every possible value, multiple underlying histories may have a unique correct projection. An ambiguous history alone does not establish a defective task.

When making a control, change both the media and all dependent labels consistently. Verify that the new order still meets the instructions. Run the original scorer with the shared prediction, include a failing control and check the exact version. The box model cannot certify arbitrary joint gates. Keep task answers and derived witnesses private during blind testing.
