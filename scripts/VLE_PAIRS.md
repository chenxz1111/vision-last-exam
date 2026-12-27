# Matched media and reference checks

Use this optional extension of [the input audit](VLE_SHORTCUTS.md) to
test a saved solution against two observations of the same task. A is
the original. For B, replace selected media at the original paths.
Keep the prompt and grading code fixed. Include a comparable control
where the correct answer stays the same.

## Before running

Use Python 3.11+, Git for a checkout, Bash and the task's verifier
dependencies. Review the checkout and the cases first. Both commands run
`tests/test.sh` locally with the user's privileges. Temporary directories
provide file separation only. Use an isolated machine for untrusted inputs.

For each case, verify the changed observation separately from the grader.
For example, check the decoded frame sequence, presentation times and
audio samples after exchanging two recordings. Derive the new reference
from the recording IDs. Check that time labels, event boundaries, file
metadata and unchanged inputs support the interpretation. Match any
re-encoding or format changes across controls. Keep container-only tests
and cases with disputed original labels in separate strata.

## Private case file

Each file contains a nonempty JSON array. Paths are relative to that
file or absolute. This example illustrates the schema with placeholders.

```json
[
  {
    "id": "swap01",
    "task": "example-task-001",
    "kind": "change",
    "mechanism": "Exchange two events of different classes.",
    "evidence": "Frame and audio checks in check01.json. Labels follow the event IDs.",
    "files": [{"name": "input.mp4", "path": "edited/input.mp4"}],
    "gt_b": "edited/gt.json",
    "answer_a": "original/answer.json",
    "answer_b": "edited/answer.json"
  }
]
```

- Use unique ASCII IDs with letters, digits, underscores or hyphens.
  `files` lists replacements for existing image, video or audio assets
  relative to the task's `environment/assets/`. All other inputs are copied.
  Supply additional cases with repeated `--cases` flags.
- A uses the original `tests/gt.json`. Optional `gt_a` must match it.
  B supplies data only. If the task has `tests/masks/`, provide the same
  relative PNG names in `masks/` next to `gt_b`. Other verifier resources
  remain unchanged. Check that the verifier reads these relative paths.
- Answers are known passing examples in submission format. They can point
  to the same file for an `invariant` case. All four binary grades must
  match the declared relation. The tool checks file identities and exact
  copies of private reference data in replacements. The researcher must
  check for embedded answers, invalid media and insufficient evidence.
  The program records the evidence description without evaluating it.

## Prepare, isolate, replay

From the repo root, choose fresh output directories outside the tasks.

```sh
seal=$(python3 scripts/vle_pairs.py --repo . --out /tmp/pairs prepare \
  --cases /private/cases.json)
# Save the printed digest separately, before any solver runs.
printf '%s\n' "$seal"
```

For sparse checkouts, add `--media-repo ROOT` after `prepare` to supply
missing assets with the same Git blob IDs. Preparation writes
`sealed.json`, `private/` and `inputs/<ticket>/`. The seal binds the input,
reference, implementation and verifier digests. Keep the run private.

Randomize dispatch. In each fresh, isolated context, deliver only the
contents of **one** ticket, with `instruction.md` as the prompt and the
contents of `workspace/` as the public files. Use identical budgets.
Normalize filesystem metadata during handoff. Withhold the ticket, sibling
directories, private references, case files, checkout and other runs.
Log provenance and access separately. Collect raw answer files under
`/private/answers/<ticket>/answer.json` outside the run.

```sh
python3 scripts/vle_pairs.py --repo . --out /tmp/pair-scores score \
  --run-dir /tmp/pairs --digest "$seal" --answers /private/answers
python3 -B -m unittest discover -s scripts -p 'test_vle_pairs.py'
```

## Read the result

In `pairs.json`, rows of a matrix are **references A, B** and columns are
**submissions A, B**. Entries use the original binary reward. No model is
called. Every archive has provenance `unverified_archive`.

| Case | Expected matrix | Result |
|---|---|---|
| `change` | `[[1,0],[0,1]]` | `specific` |
| `invariant` | `[[1,1],[1,1]]` | `stable` |

If both submissions pass their own reference but cross-grades differ from
expectation, inspect `cross_accepted` (change) or `invariant_disagreement`.
`a_only` or `b_only` identifies the single own-reference pass. `swapped`
means only the two cross-grades pass. `neither` covers other double misses.
Missing answers and verifier errors have null matrices and separate counts.
Verifier errors return exit code 2. Integrity failures abort the run.

Passing these checks establishes compatibility of submitted answers with
a grading relation. A solver can follow a spurious cue that moves with an
event. Test this by moving just the cue, then moving the event while holding
the cue fixed. Include an equally sized off-target edit. Report the raw
counts, independent reference checks and selection limits. These checks
alone cannot establish physical truth, uniqueness or model behavior.
