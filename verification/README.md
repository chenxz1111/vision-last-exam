# Reproducing four VLE solvability checks

These are supplementary author checks for four public task revisions. The inputs, instructions, key and verifier files are pinned by SHA-256 in [manifest.json](manifest.json). The checks do not need the upstream repository's other tasks or an API key. Use the original files, including the exact media bytes.

## Run one check

Use Python 3.10 or later with NumPy, Pillow and OpenCV with H.264 support. Leave assertions enabled. Run the following from the root of this evidence branch. Set PR to 85, 86, 95 or 119. If the corresponding task is already checked out locally, just run the final command with its task directory and a fresh output directory. The checkout step uses a temporary directory and downloads only the selected task and top-level Git files.

```sh
PR=119
task=$(python3 -c 'import json,sys; print(json.load(open("verification/manifest.json"))[sys.argv[1]]["task"])' "$PR")
rev=$(python3 -c 'import json,sys; print(json.load(open("verification/manifest.json"))[sys.argv[1]]["commit"])' "$PR")
scratch=$(mktemp -d)
git -C "$scratch" init -q
git -C "$scratch" remote add origin https://github.com/vision-last-exam/vision-last-exam.git
git -C "$scratch" sparse-checkout init --cone
git -C "$scratch" sparse-checkout set "tasks/$task"
git -C "$scratch" fetch --depth=1 --filter=blob:none origin "$rev"
git -C "$scratch" checkout -q --detach FETCH_HEAD
python3 verification/verify.py "$PR" "$scratch/tasks/$task" "$scratch/check"
```

Use only trusted checkouts. The traffic audit loads the pinned task's solution module to compare its contour extractor with an independent connected-component method. The wrapper hashes the expected files before analysis. The reconstruction code checks answers against the public key only after computing them. This is a reproducibility package, not a blind solving environment.

## What each script tests

- **85, tide dials.** [tide_independent.py](tide_independent.py) contains a visual transcription of printed scale labels, directions and thresholds. It fits two circular scales, extracts 1,152 samples and reports per-gate margins for independent one-pixel radial errors. The 22 windows and their boundary codes agree. The tightest remaining margin is 1.315 cm. The guarantee assumes correct label recognition and indexing.
- **86, relay probes.** [relay_independent.py](relay_independent.py) uses visually transcribed wiring diagrams and control labels, then samples the original video. It computes circuit connectivity for all 16,384 actuator states, filters the 364 fault hypotheses per panel, and enumerates adaptive and fixed diagnostic plans. The output includes the alternatives before applying the specified tie-breaks.
- **95, traffic encounters.** [traffic_envelope.py](traffic_envelope.py) compares 352 decoded frames, two geometric extractors and all frame offsets. It bounds triangulation, association, motion cost and the final comparisons for independent physical bearing perturbations of ±0.02 degrees. The numerical bounds assume fixed post IDs, colors, stroke counts and pivots. They do not cover arbitrary segmentation errors or re-encoding. Floating point operations are not formally interval-certified.
- **119, textile registration.** [independent_stn.py](independent_stn.py) searches the image and CSV data from scratch using difference constraints. It records feasible matches, joint solutions and leave-one-record-out counts. [textile_rounding.py](textile_rounding.py) then cross-checks all 43,013,852 square means and uses rational elimination to recover the step and probe parameters from the matching witnesses. All eight surveys together yield one joint solution. Omitting any one leaves 4 to 768 assignments, depending on the survey.

These are Codex-assisted author checks. They use explicit assumptions and, where indicated, transcribed information. They do not establish a model pass rate or constitute independent human blind solves. Code follows the repository MIT license.
