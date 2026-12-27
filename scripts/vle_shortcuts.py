"""Prepare VLE input ablations and compare saved submissions using the task's verifier.

Use only trusted tasks. Verification executes tests/test.sh locally.
See VLE_SHORTCUTS.md for the isolated handoff and interpretation of control runs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

from vle_inputs import (AuditError, VARIANTS, checksum, describe, files_under, git_media,
                        implementation_id, inventory, public_path, regular, task_names,
                        verifier_id, write_json)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("scan", "prepare", "score"))
    p.add_argument("--repo", type=Path, required=True, help="VLE root containing tasks/")
    p.add_argument("--media-repo", type=Path, action="append", default=[],
                   help="additional source of matching Git blobs for sparse checkouts")
    p.add_argument("--task", action="append", help="task ID, repeatable")
    p.add_argument("--out", type=Path, required=True, help="new output directory")
    p.add_argument("--variant", choices=VARIANTS, action="append")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--factor", type=int, default=8)
    p.add_argument("--shuffle-block", type=int, default=8,
                   help="number of frames per local permutation (2–64)")
    p.add_argument("--answers", type=Path, help="root containing TASK/VARIANT/answer.json")
    p.add_argument("--run-dir", type=Path, help="prepare output to check while grading")
    p.add_argument("--timeout", type=int, default=60, help="seconds per verifier")
    return p


def read(path, limit=16 << 20):
    with regular(path).open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise AuditError(f"oversized file: {path.name}")
    return data


def strict_json(data, *, check_trimmed=False):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs) or (check_trimmed and len({k.strip() for k in obj}) != len(obj)):
            raise AuditError("ambiguous diagnostics")
        return obj

    def reject(_):
        raise AuditError("non-finite diagnostics")

    try:
        return json.loads(data, object_pairs_hook=unique, parse_float=Decimal, parse_constant=reject)
    except InvalidOperation as exc:
        raise AuditError("invalid decimal") from exc


def object_json(path):
    data = strict_json(read(path))
    if not isinstance(data, dict):
        raise AuditError("invalid diagnostics")
    return data


def grade(task, raw, timeout):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        workspace, logs = root / "workspace", root / "logs"
        workspace.mkdir()
        logs.mkdir()
        prediction = workspace / "answer.json"
        prediction.write_bytes(raw)
        env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL") if k in os.environ}
        env.update(VLE_WORKSPACE_DIR=str(workspace), VLE_LOG_DIR=str(logs),
                   VLE_PRED_FILE=str(prediction), VLE_PYTHON=sys.executable,
                   HOME=tmp, TMPDIR=tmp, PYTHONDONTWRITEBYTECODE="1",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with subprocess.Popen(["bash", task / "tests/test.sh"], env=env, cwd=root,
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, start_new_session=True) as proc:
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise AuditError("verifier timeout") from None
        if code:
            raise AuditError(f"verifier exit {code}")
        if os.path.lexists(logs / "reward.json"):
            raise AuditError("unexpected reward.json can override reward.txt")
        token = read(logs / "reward.txt", 64).strip()
        if not re.fullmatch(rb"[01](?:\.0+)?", token):
            raise AuditError("nonbinary reward")
        reward = int(token[:1])
        report = object_json(logs / "report.json")
        if "reward" in report and (type(report["reward"]) not in (int, Decimal)
                                   or report["reward"] != reward):
            raise AuditError("inconsistent reward")
        return reward


def prepared_runs(root):
    """Discover planned trials even if an entire task has no submissions."""
    index = object_json(root / "prepared.json")
    runs = {}
    if index.get("schema") != 1 or not isinstance(index.get("runs"), list):
        raise AuditError("invalid preparation index")
    for row in index["runs"]:
        if not isinstance(row, dict):
            raise AuditError("invalid preparation entry")
        name, variant = row.get("task"), row.get("variant")
        if (not isinstance(name, str) or variant not in VARIANTS
                or variant in runs.setdefault(name, {})):
            raise AuditError("invalid or duplicate preparation entry")
        runs[name][variant] = row
    if not runs:
        raise AuditError("empty preparation index")
    return runs


def check_manifest(root, task, variant, fingerprint, entry):
    base = public_path(root, Path(task.name, variant))
    path = base / "manifest.json"
    if checksum(path) != entry.get("manifest_sha256"):
        raise AuditError("manifest has changed")
    m = object_json(path)
    if ((m.get("schema"), m.get("task"), m.get("variant")) != (1, task.name, variant)
            or m.get("status") != entry.get("status")):
        raise AuditError("manifest identity mismatch")
    if (m.get("instruction_sha256") != checksum(task / "instruction.md")
            or fingerprint != m.get("verifier_sha256")):
        raise AuditError("instruction or verifier has changed")
    if m.get("status") == "not_applicable":
        return None
    if m.get("status") != "ready":
        raise AuditError("variant preparation failed")
    files = files_under(base / "input")
    if files != m.get("inputs") or files.get("instruction.md") != m["instruction_sha256"]:
        raise AuditError("input has changed")
    workspace = base / "input/workspace"
    if not workspace.is_dir():
        raise AuditError("workspace missing")
    if {p.name for p in workspace.parent.iterdir()} != {"instruction.md", "workspace"}:
        raise AuditError("unexpected input entry")
    if variant == "prompt" and any(workspace.iterdir()):
        raise AuditError("unexpected prompt input")
    # Empty subdirectories have no file digest but their names are solver-visible.
    if any(p.is_dir() and not any(p.iterdir()) for p in workspace.rglob("*")):
        raise AuditError("unexpected empty input directory")
    return entry["manifest_sha256"]


def prompt_evidence(answer, raw, row, task):
    """A solver's optional record is a claim only. Never change the verifier's reward."""
    try:
        value = strict_json(raw, check_trimmed=True)
    except (AuditError, ValueError, RecursionError):
        return "inspect_answer"
    if not isinstance(value, (dict, list)) or not value:
        return "inspect_answer"
    if "manifest_sha256" not in row:
        return "no_manifest"
    path = answer.with_name("prompt_run.json")
    try:
        if not path.is_symlink() and not path.exists():
            return "no_record"
        record = object_json(path)
        if (record.get("task") == task.name and record.get("offline") is True
                and record.get("completed") is True
                and isinstance(record.get("solver"), str) and record["solver"].strip()
                and record.get("instruction_sha256") == checksum(task / "instruction.md")
                and record.get("answer_sha256") == row["answer_sha256"]
                and record.get("kind") in ("blind", "guess", "probe")):
            return "reported_" + record["kind"]
    except (AuditError, OSError, ValueError, RecursionError):
        pass
    return "invalid_record"


def by_variant(results):
    """Keep raw hits visible even when the original or codec control did not pass."""
    summary = {}
    for variant in VARIANTS:
        rows = [r for r in results if r["variant"] == variant]
        if not rows:
            continue
        graded = [r for r in rows if r["status"] == "graded"]
        item = {"statuses": dict(Counter(r["status"] for r in rows)),
                "hits": sum(r["reward"] for r in graded)}
        if variant == "prompt":
            item["zeroes_by_evidence"] = dict(Counter(
                r["prompt_evidence"] for r in graded if r["reward"] == 0))
        if variant != "original":
            pairs = [r for r in graded if r["comparison"] in
                     ("score_drop", "review_retained_score", "control_pass", "control_drop")]
            item.update(paired=len(pairs), paired_hits=sum(r["reward"] for r in pairs))
        summary[variant] = item
    return summary


def modality_summary(rows):
    """Count only complete, fixed-reference triples within one score invocation."""
    order = ("original", "audio_only", "mute")
    groups = {}
    for row in rows:
        variant = row["variant"]
        if variant not in order:
            continue
        group = groups.setdefault(row["task"], {})
        if variant in group:
            raise AuditError("duplicate task and variant in score batch")
        reward = row["reward"]
        if row["status"] == "graded":
            if type(reward) is not int or reward not in (0, 1):
                raise AuditError("nonbinary modality score")
        elif row["status"] not in ("missing", "not_applicable", "error") or reward is not None:
            raise AuditError("invalid ungraded modality score")
        group[variant] = row

    # Rows outside a requested three-way comparison still count in by_variant.
    profiles = {format(i, "03b"): 0 for i in range(8)}
    incomplete = {}
    for name, group in sorted(groups.items()):
        missing = {v: group[v]["status"] if v in group else "not_requested"
                   for v in order if v not in group or group[v]["status"] != "graded"}
        if missing:
            incomplete[name] = missing
            continue
        profiles["".join(str(group[v]["reward"]) for v in order)] += 1

    return {
        "order": list(order), "complete": sum(profiles.values()),
        "incomplete": incomplete, "profiles": profiles,
        "passing_original": sum(n for key, n in profiles.items() if key[0] == "1"),
        "retained_on_either": profiles["110"] + profiles["101"] + profiles["111"],
        "retained_on_both": profiles["111"],
        "reduced_only": profiles["010"] + profiles["001"] + profiles["011"],
    }



def compare(rows):
    """An imported answer can indicate a candidate only. Its provenance is unauthenticated."""
    base = next((row for row in rows if row["variant"] == "original"), {})
    control = next((row for row in rows if row["variant"] == "roundtrip"), {})
    for row in rows:
        if row["variant"] == "original" or row["status"] != "graded":
            continue
        if base.get("status") != "graded" or base["reward"] != 1:
            row["comparison"] = "no_passing_control"
        elif row["variant"] == "roundtrip":
            row["comparison"] = "control_pass" if row["reward"] else "control_drop"
        elif row["variant"] in ("lowres", "sparse", "shuffle") and control.get("reward") != 1:
            row["comparison"] = "codec_control_unavailable"
        elif row["reward"] == 0:
            row["comparison"] = "score_drop"
        else:
            row["comparison"] = "review_retained_score"
        if "answer_sha256" in base:
            row["same_bytes_as_control"] = row["answer_sha256"] == base["answer_sha256"]


def score(args, names, plan):
    results = []
    for name in names:
        task = args.repo / "tasks" / name
        subset = []
        variants = args.variant or [v for v in VARIANTS
                                    if (args.answers / name / v).exists()
                                    or v in plan.get(name, {})]
        if not variants:
            raise AuditError(f"no known variant for {name}")
        fingerprint = None
        for variant in dict.fromkeys(variants):
            row = {"task": name, "variant": variant, "reward": None, "status": "error"}
            subset.append(row)
            try:
                fingerprint = fingerprint or verifier_id(task)
                row["verifier_sha256"] = fingerprint
                answer = public_path(args.answers, Path(name, variant, "answer.json"))
                if args.run_dir:
                    entry = plan.get(name, {}).get(variant)
                    if entry is None:
                        raise AuditError("variant not present in preparation index")
                    manifest = check_manifest(args.run_dir, task, variant, fingerprint, entry)
                    if manifest is None:
                        if answer.exists():
                            raise AuditError("answer for inapplicable variant")
                        row["status"] = "not_applicable"
                        continue
                    row["manifest_sha256"] = manifest
                if not answer.exists():
                    row["status"] = "missing"
                    continue
                raw = read(answer)
                row["answer_sha256"] = hashlib.sha256(raw).hexdigest()
                row["reward"] = grade(task, raw, args.timeout)
                row["status"] = "graded"
                if variant == "prompt":
                    row["prompt_evidence"] = prompt_evidence(answer, raw, row, task)
            except (AuditError, OSError, ValueError, RecursionError) as exc:
                row["error"] = str(exc) if isinstance(exc, AuditError) else type(exc).__name__
        compare(subset)
        results.extend(subset)
    counts = Counter(r["status"] for r in results)
    report = {"schema": 1, "implementation_sha256": implementation_id(),
              "preparation_sha256": checksum(args.run_dir / "prepared.json") if plan else None,
              "evidence": "unverified_archive", "statuses": dict(counts),
              "comparisons": dict(Counter(r["comparison"] for r in results if "comparison" in r)),
              "by_variant": by_variant(results), "results": results}
    if any(r["variant"] == "audio_only" for r in results):
        report["modality_comparison"] = modality_summary(results)
    write_json(args.out / "scores.json", report)
    print(json.dumps(report["statuses"]))
    return 2 if counts["error"] else 0


def main(argv=None):
    args = parser().parse_args(argv)
    args.repo = args.repo.resolve()
    args.media_repo = [root.resolve() for root in args.media_repo]
    if args.action == "prepare" and not (args.task and args.variant):
        raise AuditError("prepare needs explicit --task and --variant")
    if not 2 <= args.factor <= 64 or args.timeout < 1:
        raise AuditError("factor must be 2 to 64 and timeout must be positive")
    if not 2 <= args.shuffle_block <= 64:
        raise AuditError("shuffle-block must be 2 to 64")
    args.out = args.out.resolve()
    if any(args.out.is_relative_to(root / "tasks") for root in [args.repo, *args.media_repo]):
        raise AuditError("refusing to write into task directories")
    plan = {}
    if args.action == "score":
        if not args.answers or not args.answers.is_dir():
            raise AuditError("score requires an existing --answers directory")
        roots = [args.answers] + ([args.run_dir] if args.run_dir else [])
        if any(p.is_symlink() or args.out.is_relative_to(p.resolve()) for p in roots):
            raise AuditError("use separate input, answer and output directories without symlinks")
        if args.run_dir:
            prepared, archive = args.run_dir.resolve(), args.answers.resolve()
            if archive.is_relative_to(prepared) or prepared.is_relative_to(archive):
                raise AuditError("keep answers separate from prepared inputs")
            plan = prepared_runs(prepared)
        if not args.task:
            args.task = set(plan) | {p.name for p in args.answers.iterdir() if p.is_dir()}
            if not args.task:
                raise AuditError("empty answer archive")
    names = task_names(args.repo, args.task)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.action == "score":
        return score(args, names, plan)
    head, index = git_media(args.repo)
    records = [describe(args.repo, name, index, args.media_repo) for name in names]
    summary = inventory(args.out, [t for t, _ in records], head)
    print(json.dumps(summary))
    if args.action == "prepare":
        from vle_variants import prepare
        return prepare(args, records, head)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (AuditError, OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"audit error: {error}")
