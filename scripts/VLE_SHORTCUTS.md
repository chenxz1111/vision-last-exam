# Controlled visual input comparisons

Does a solution still pass with a single frame, no audio, or no media at all?
Use `vle_shortcuts.py` to prepare matched inputs, run a solver separately, then
regrade the saved files with the same task verifier. A retained score is a lead
to investigate. It cannot establish how the solver got the answer.

This is an opt-in diagnostic. It makes no model requests, executes no trajectory
commands, and changes no task files or benchmark scores.

**Use trusted checkouts and media only.** Scoring runs the checkout's
`tests/test.sh` directly on the host. The temporary directories isolate files
between runs. Use a separate sandbox for untrusted code.

## Quick start

Use Python 3.11+ on Linux or macOS. Inventory and prompt-only preparation need
the standard library and Git for a Git checkout. Video transformations need
FFmpeg with libx264rgb and ffprobe. Install Pillow and NumPy for pixel operations.
`VLE_FFMPEG` and `VLE_FFPROBE` override executable paths. The optional
imageio-ffmpeg package can provide FFmpeg. Install the task's verifier
dependencies in the Python environment used for scoring.

From the repository root, choose new output directories outside `tasks/`.

```sh
run=$(mktemp -d)
task=game-15puzzle-blind-001
python3 -B scripts/vle_shortcuts.py scan --repo . --out "$run/inventory"
python3 -B scripts/vle_shortcuts.py prepare --repo . --out "$run/prepared" \
    --task "$task" --variant original --variant prompt \
    --variant first --variant last --variant roundtrip --variant shuffle
mkdir "$run/answers"
```

Inspect `prepared.json` before handing out inputs. For each ready condition,
give the solver an isolated copy of **only** the corresponding
`$run/prepared/TASK/VARIANT/input/` tree. Present `instruction.md` and place
the contents of `workspace/` in a fresh `/workspace`. Parent directories contain
evaluation metadata. Keep them, other trials, repository files, network access
and credentials outside the solver's environment.

Save each original submission as `$run/answers/TASK/VARIANT/answer.json`.
Preserve raw bytes, including duplicate keys and numeric spellings. Leave the
prepared inputs unchanged. Use a separate answers tree for each replicate.

```sh
python3 -B scripts/vle_shortcuts.py score --repo . --out "$run/graded" \
    --run-dir "$run/prepared" --answers "$run/answers"
python3 -m json.tool "$run/graded/scores.json"
```

Running this before recording answers is a dry run. All applicable entries
will be `missing`. Pick a new output directory to score the real submissions.

## What each condition changes

Repeat `--task` and `--variant` to select a set explicitly. No whole-corpus
transcode runs by default. Lossless video can take much more disk space than
the source. All conditions preserve the original prompt. All except `prompt`
also retain auxiliary CSV and JSON files.

| Variant | Visible inputs |
|---|---|
| `original` | All public assets, copied byte for byte. |
| `prompt` | An empty workspace. |
| `first`, `last` | One silent frame per video at the original filename, plus any still references. On still-only tasks, only the lexicographically first or last image. |
| `mute` | Remove standalone WAVs and remux video without audio, copying compressed video packets. |
| `lowres` | Downsample with a box filter, then use nearest neighbors to restore the original dimensions. |
| `sparse` | Keep only the top left pixel of each square block and repeat it across the block, including partial edges. |
| `shuffle` | Reorder frames within each block, keeping blocks and audio in their original order. Still references stay unchanged. |
| `roundtrip` | Pass images and videos through the re-encoding path without reducing spatial or temporal evidence. |

The spatial factor (`--factor`) and temporal block size (`--shuffle-block`)
each default to 8 and range from 2 to 64. Video processing buffers at most
one block of RGB frames plus codec buffers. Within a block, frames are sorted
by the SHA-256 digest of UTF-8 `seed:frame_index` using absolute zero-based
indices. Identity permutations of length greater than one rotate left once.
The same seed (default 0) gives the same order across equal-length clips.
Local chronology and redundant evidence may survive.

Full video transcodes require matching nominal and average rates, regular
presentation timestamps to within one time-base tick and, for embedded
audio, zero video start time. Unsupported timing needs a separate analysis.
Decoded right-angle rotations are baked into the pixels. Video is encoded
losslessly from RGB24. Color conversion, JPEG compression, timing and
container metadata can still change. Check the timing of sensitive clips and
use `roundtrip` as a control for `lowres`, `sparse` and `shuffle`. Endpoints
discard both motion and audio, so test `mute` separately when relevant.

## Inventory and provenance

`inventory.csv` summarizes the local tasks with a `task.toml`.
`inventory.json` also lists asset paths, local hashes and Git object IDs.
In a sparse checkout, the HEAD tree can list assets missing locally. Supply
one or more `--media-repo ROOT` copies with the same directory layout for
`scan` and `prepare`. The first existing copy of a tracked asset must match its
Git blob. Missing media, LFS pointers or mismatches block media-dependent
preparation. A prompt-only run can still proceed.

For a task outside the HEAD tree, check that the files under
`environment/assets/` are all public inputs. The tool copies this layout
without interpreting Dockerfiles. It supports MP4, JPEG, PNG, WAV, CSV and
JSON assets and rejects linked files and reserved answer filenames.

Preparation records a manifest per condition, including input and verifier
digests, operations and parameters. The preparation index binds each manifest
to the planned trial. Passing `--run-dir` checks these records and includes
tasks with no saved submissions. Omit it only for a diagnostic replay of an
existing archive. In that case only directories present in the archive or
selected explicitly are discoverable. Neither mode authenticates who wrote
an answer or what they saw. The report states `unverified_archive`.

## Interpreting scores

The grader supplies only the answer file (maximum 16 MiB) in a fresh
workspace. It supports verifiers using this file and their own test data.
`--timeout` sets a per-verifier limit in seconds (default 60).

- `graded` carries a binary reward. `missing`, `not_applicable` and `error`
  carry null rewards. A timeout, nonzero verifier exit, invalid reward or
  inconsistent report is an error. Preparation or scoring with any per-case
  error exits 2. Check diagnostics before using a partial run.
- Compare only with a passing original. Spatial and shuffle comparisons
  also require a passing re-encoding control. A retained score is marked
  `review_retained_score`. Byte-identical submissions are flagged separately.
- Use fresh sessions with identical budgets, preprocessing and stopping
  rules. Record which inputs were accessed, solver identity, failures and
  withheld submissions separately. Guessing, prior knowledge or redundant
  evidence can preserve a score. Changed formats can cause a drop.
  Replicate findings on held-out inputs before making a performance claim.

## Synthetic tests

```sh
python3 -B -m unittest discover -s scripts -p 'test_vle_shortcuts.py' -v
```

These tests need no benchmark media or model credentials. Media tests skip
when their dependencies are unavailable.
