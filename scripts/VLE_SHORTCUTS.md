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
FFmpeg with libx264rgb and ffprobe. RGB decoding uses `-fps_mode passthrough`
or the older `-vsync 0` if needed. MP4 stream copies for mute and audio-only
also require the muxer's `-movie_timescale` option. Install Pillow and NumPy
for pixel operations.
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

## Does either modality suffice?

Use the same English prompt and three fresh workspaces. For the matching tasks,
the two media types may be supplied in separate files. Keep the filenames and
drop just the unavailable side. Embedded audio stays in an audio-only MP4 so
the original path still works with FFmpeg.

```sh
run=$(mktemp -d)
python3 -B scripts/vle_shortcuts.py prepare --repo . --out "$run/inputs" \
    --task art-av-tapdance-sync-001 --task geo-tile-hollow-001 \
    --variant original --variant audio_only --variant mute
mkdir "$run/answers"
# Save independent submissions in TASK/VARIANT/answer.json, as above.
python3 -B scripts/vle_shortcuts.py score --repo . --out "$run/graded" \
    --answers "$run/answers" --run-dir "$run/inputs"
```

When scoring `audio_only`, `scores.json` includes `modality_comparison`.
Each key in `profiles` gives three binary scores in order
`original`, `audio_only`, `mute`. For example, `101` means that the original
and muted input passed but the audio-only submission did not. A task without
three grades appears under `incomplete`, with a reason for each gap.
The separate `by_variant` comparisons still include valid pairs.

Use `passing_original` as the denominator for `retained_on_either` and
`retained_on_both`. If it is zero, retention is undefined. `reduced_only`
counts tasks that passed a reduced condition after scoring zero on the
original. Do not pool different solvers or repeats in one answers tree.
Run a separate `prompt` control for plausible guesses or
answer-bearing examples. Use [paired reference checks](VLE_PAIRS.md)
when changing which answer is correct.

## Blind prompt-only check

For the [non-visual baseline](../docs/TASK_DESIGN.md#41-zero-leakage--non-visual-shortcut-prevention),
run `prompt` in a fresh, offline session. Show only the instruction text.
Do not share previews, filenames from the source task, examples from prior
trials, or feedback. The workspace must be empty, including subdirectories.
Keep the original session log private for human review.

The external runner can save an optional `prompt_run.json` beside its archived
`answer.json`, outside the solver's workspace. For example:

```json
{
  "task": "demo-001",
  "solver": "local-solver-v1",
  "kind": "blind",
  "offline": true,
  "completed": true,
  "instruction_sha256": "<SHA-256 of instruction.md delivered to this session>",
  "answer_sha256": "<SHA-256 of the raw submitted bytes>"
}
```

Set `kind` to `guess` for a guess or `probe` for a fixed rule or fixture.
Use `blind` only for a fresh attempt to solve the task from its text.
With `--run-dir`, the tool compares the task and both byte digests. It
cannot authenticate the runner, its isolation, or the claims in this file.
The record never affects the task reward.

Inspect `by_variant.prompt.hits` even if the original failed or was omitted.
Investigate every hit for leakage, regular label patterns, prior knowledge
or chance. `zeroes_by_evidence` separates `reported_blind`, `reported_guess`
and `reported_probe` from `no_manifest`, `no_record` and `invalid_record`
(including incomplete runs). Empty, malformed or scalar JSON and
keys colliding before or after whitespace trimming go to `inspect_answer` first. A zero on an empty object tests the grader.
Even for `reported_blind`, review the log and check schema validity, time
limits and the solver's actual inputs before interpreting a zero. This
diagnostic cannot certify random-guess odds or a frontier-model failure.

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
| `audio_only` | Omit stills and silent videos, keep standalone WAVs and copy the audio track of each audiovisual MP4. |
| `mute` | Remove standalone audio (WAV or audio-only MP4) and remux video without audio, copying compressed video packets. |
| `lowres` | Downsample with a box filter, then use nearest neighbors to restore the original dimensions. |
| `sparse` | Keep only the top left pixel of each square block and repeat it across the block, including partial edges. |
| `shuffle` | Reorder frames within each block, keeping blocks and audio in their original order. Still references stay unchanged. |
| `roundtrip` | Pass images and videos through the re-encoding path without reducing spatial or temporal evidence. |

Both conditions need a visual and an audio source. They check standalone WAVs
with ffprobe before retaining or removing them. Omitted assets leave no
empty subdirectories. Scoring with a manifest rejects extra directories.
The `audio_only` transform
requires a single audio track per audio-bearing file. Both remuxes check
codec and packet count and request timestamp preservation. Check packet
timing, decoded samples and metadata before attributing a difference to
missing evidence. A final packet duration may change even when all decoded
samples are identical.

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
  carry null rewards. A timeout, nonzero verifier exit, invalid reward, extra
  `reward.json` or inconsistent report is an error. Preparation or scoring with any per-case
  error exits 2. Check diagnostics before using a partial run.
- Compare only with a passing original. Spatial and shuffle comparisons
  also require a passing re-encoding control. A retained score is marked
  `review_retained_score`. Byte-identical submissions are flagged separately.
- `by_variant` reports raw `hits` among `statuses.graded`. For other conditions
  relative to the original, `paired_hits` and `paired` count only graded rows
  with the required passing controls. These are submission counts, including
  guesses and fixtures. A denominator of zero means no eligible comparison.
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

## Matched observations

For interventions with a second reference and known passing answers,
see [matched media and reference checks](VLE_PAIRS.md). This optional
workflow cross-grades both submissions against both references.

## Optional AAC packet-size control

Can an author recover the substitution labels from packet sizes on **new**
recordings? Run this separately from solver preparation and native grading.
The checker reads trusted local files with ffprobe and prints only aggregate
agreement counts and digests. It never stages labels in a solver workspace.

Use Python 3.11+ and ffprobe as above. For example, create a public profile
and a private manifest outside the repository. The following four windows
and labels are illustrative. Replace both with your own observations.

```json
{"rule":"speech","balanced":true,"windows_48k":[[0,48000],[48000,96000],[96000,144000],[144000,192000]]}
```

```json
[{"file":"session.mp4","labels":[0,1,0,1]}]
```

```sh
python3 -B scripts/vle_packets.py profile.json
python3 -B scripts/vle_packets.py profile.json private/manifest.json
```

The first command validates and hashes the profile without loading any media.
Record it, the checker revision, ffprobe version and the session split before
looking at outcomes. Use ordered disjoint half-open windows in 48,000 ticks
per second on the file timeline. Packet start PTS is converted exactly from
the stream time base. Check alignment, edit lists and title cards separately.
Each group needs one local MP4 or M4A with exactly one AAC stream, a path
relative to the manifest directory and one binary label per window
(1 = substituted). ffprobe may read media payloads. Only PTS and size enter
the decision rule.

- For `speech`, require balanced labels and mark the higher half of per-window
  maxima. For `foley`, set `balanced` to false. Sort per-window means, split
  into two nonempty groups minimizing within-group squared error and mark the
  higher group. No class-count constraint applies to Foley.
- Missing windows, tied statistics and tied optima yield a group abstention
  and zero correct items. `exact` counts entirely correct groups. Also report
  the reversed rule, constant packet sizes and removal of the packet table.
  Invalid input or probe failure exits 2 without partial results.
- Keep remuxes, alternate encodes and repeated sessions in separate paired
  runs. Duplicate size and relative PTS sequences within a run are rejected.
  Other source overlap requires manual review. Keep the files and manifest
  private. Agreement on these controls does not establish native task credit,
  label errors or a model's strategy.
