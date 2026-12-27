"""Validate references and cross-grade blinded input pairs with the native VLE verifier.

Only run with trusted checkouts and reviewed cases. See VLE_PAIRS.md.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import os
from pathlib import Path
import re
import secrets
import shutil
import sys
import tempfile

from vle_inputs import (AuditError, TYPES, checksum, describe, files_under, git_media,
                        implementation_id, public_path, regular, task_names,
                        verifier_id, write_json)
from vle_shortcuts import grade, read, strict_json


def require(condition, message):
    if not condition:
        raise AuditError(message)


def ident(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value),
            "invalid identifier")
    return value


def implementation():
    return [implementation_id(), checksum(Path(__file__))]


def at(root, name):
    require(isinstance(name, str) and name, "missing file path")
    p = Path(name)
    return regular(p if p.is_absolute() else root / p)


def copy_file(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(regular(src), dest)


def masks(task):
    path = task / "tests/masks"
    if not path.exists():
        return []
    names = list(files_under(path))
    require(all(s.endswith(".png") for s in names), "unsupported auxiliary mask")
    return names


def stage_reference(task, gt, dest):
    # The alternative reference may replace data only. Never copy verifier
    # source, shell scripts or arbitrary auxiliary files from the case.
    strict_json(read(gt))
    copy_file(gt, dest / "gt.json")
    for name in masks(task):
        src = public_path(gt.parent, Path("masks", name))
        copy_file(src, dest / "masks" / name)


def matrix(task, alt, answers, timeout):
    """Rows are the A and B references. Columns are the A and B submissions."""
    with tempfile.TemporaryDirectory() as tmp:
        variant = Path(tmp)
        shutil.copytree(task / "tests", variant / "tests")
        stage_reference(task, alt / "gt.json", variant / "tests")
        return [[grade(owner, answer, timeout) for answer in answers]
                for owner in (task, variant)]


def classify(kind, scores):
    expected = {"change": [[1, 0], [0, 1]], "invariant": [[1, 1], [1, 1]]}
    require(kind in expected, "unknown pair kind")
    if scores == expected[kind]:
        return "specific" if kind == "change" else "stable"
    if scores[0][0] and scores[1][1]:
        return "cross_accepted" if kind == "change" else "invariant_disagreement"
    if scores[0][0]:
        return "a_only"
    if scores[1][1]:
        return "b_only"
    if scores == [[0, 1], [1, 0]]:
        return "swapped"
    return "neither"


def same_reference(a, b):
    # Python equality alone would accept true as 1, including in nested objects.
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_reference(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same_reference(x, y) for x, y in zip(a, b))
    return a == b


def prepare_one(repo, paths, case, source, out, timeout):
    pair, name = ident(case["id"]), ident(case["task"])
    task = repo / "tasks" / name
    kind = case["kind"]
    require(kind in ("change", "invariant"), "specify change or invariant")
    require(all(isinstance(case[k], str) and case[k].strip() for k in ("mechanism", "evidence")),
            "document the transformation and its independent evidence")
    changes = {}
    for item in case["files"]:
        rel = item["name"]
        require(rel in paths and rel not in changes, "unknown or duplicate replacement")
        require(TYPES.get(Path(rel).suffix.lower()) in ("image", "audio", "video"),
                "only replace media assets")
        changes[rel] = at(source, item["path"])
        require(checksum(changes[rel]) != checksum(paths[rel]), "unchanged replacement")
    require(changes, "empty intervention")
    base = task / "tests/gt.json"
    if "gt_a" in case:
        require(same_reference(strict_json(read(at(source, case["gt_a"]))), strict_json(read(base))),
                "reference A must match the original task")
    alt = out / "private" / pair
    stage_reference(task, at(source, case["gt_b"]), alt)
    witnesses = [read(at(source, case["answer_" + side])) for side in ("a", "b")]
    hidden = {checksum(base), *files_under(alt).values()}
    hidden.update(checksum(task / "tests/masks" / name) for name in masks(task))
    hidden.update(checksum(at(source, case[key])) for key in ("gt_a", "answer_a", "answer_b")
                  if key in case)
    require(all(checksum(src) not in hidden for src in changes.values()),
            "replacement duplicates private reference data")
    scores = matrix(task, alt, witnesses, timeout)
    require(classify(kind, scores) in ("specific", "stable"),
            f"{pair}: reference controls disagree with intended relation: {scores}")
    # Avoid a fixed A-before-B order even on the researcher's host.
    trials = [None, None]
    first = secrets.randbelow(2)
    for side in (first, 1 - first):
        overlay = changes if side else {}
        ticket = secrets.token_hex(16)
        target = out / "inputs" / ticket
        target.mkdir(parents=True)
        copy_file(task / "instruction.md", target / "instruction.md")
        for rel, original in paths.items():
            copy_file(overlay.get(rel, original), target / "workspace" / rel)
        manifest = files_under(target)
        require(manifest["instruction.md"] == checksum(task / "instruction.md"),
                "prompt changed while copying")
        for rel, original in paths.items():
            require(manifest["workspace/" + rel] == checksum(overlay.get(rel, original)),
                    "input changed while copying")
        for path in [target, *target.rglob("*")]:
            os.utime(path, (946684800, 946684800))
        trials[side] = {"ticket": ticket, "sha256": manifest}
    return {"id": pair, "task": name, "kind": kind, "mechanism": case["mechanism"],
            "evidence": case["evidence"], "trials": trials, "verifier": verifier_id(task),
            "alternative": files_under(alt), "reference_scores": scores,
            "witness_sha256": [hashlib.sha256(b).hexdigest() for b in witnesses]}


def prepare(args, repo, out):
    head, index = git_media(repo)
    specs, seen = [], set()
    for file in args.cases:
        rows = strict_json(read(file))
        require(isinstance(rows, list) and rows, "expected nonempty case array")
        for row in rows:
            pair = ident(row["id"])
            require(pair not in seen, "duplicate case")
            seen.add(pair)
            specs.append((row, file.resolve().parent))
    names = task_names(repo, {ident(row["task"]) for row, _ in specs})
    plan = []
    for name in names:
        meta, paths = describe(repo, name, index, args.media_repo)
        require(meta["complete"], f"{name}: missing or mismatched inputs")
        require("unknown" not in meta["counts"], "unsupported input type")
        for row, source in specs:
            if row["task"] == name:
                plan.append(prepare_one(repo, paths, row, source, out, args.timeout))
    path = out / "sealed.json"
    write_json(path, {"schema": 1, "implementation": implementation(), "git_head": head,
                      "pairs": plan})
    print(checksum(path))


def integrity(repo, run, plan):
    require(plan["schema"] == 1 and plan["implementation"] == implementation(),
            "manifest or implementation changed")
    seen, tickets = set(), set()
    for row in plan["pairs"]:
        pair = ident(row["id"])
        require(pair not in seen and len(row["trials"]) == 2, "invalid pair")
        seen.add(pair)
        name = task_names(repo, [ident(row["task"])])[0]
        task = repo / "tasks" / name
        require(verifier_id(task) == row["verifier"], "verifier changed")
        alt = public_path(run, Path("private", pair))
        require(files_under(alt) == row["alternative"], "alternative changed")
        for trial in row["trials"]:
            ticket = ident(trial["ticket"])
            require(ticket not in tickets, "duplicate ticket")
            tickets.add(ticket)
            inputs = public_path(run, Path("inputs", ticket))
            require(files_under(inputs) == trial["sha256"], "input changed")
            require(trial["sha256"]["instruction.md"] == checksum(task / "instruction.md"),
                    "prompt changed")
            expected = {parent for key in trial["sha256"] for parent in Path(key).parents
                        if parent != Path(".")}
            actual = {p.relative_to(inputs) for p in inputs.rglob("*") if p.is_dir()}
            require(expected == actual, "unexpected input directory")
    require(seen, "empty manifest")
    require({p.name for p in (run / "inputs").iterdir()} == tickets, "unexpected input ticket")
    return tickets


def score(args, repo, out):
    run = args.run_dir.resolve()
    archive = args.answers.resolve()
    path = run / "sealed.json"
    require(checksum(path) == args.digest, "wrong seal digest")
    plan = strict_json(read(path))
    tickets = integrity(repo, run, plan)
    for child in archive.iterdir():
        require(child.name in tickets and child.is_dir() and not child.is_symlink(),
                "unexpected answer ticket")
    rows = []
    counts = {k: collections.Counter() for k in ("change", "invariant")}
    for p in plan["pairs"]:
        task = repo / "tasks" / p["task"]
        row = {k: p[k] for k in ("id", "kind", "task")}
        row.update(status="error", matrix=None, answer_sha256=[])
        try:
            answers = []
            for trial in p["trials"]:
                f = public_path(archive, Path(trial["ticket"], "answer.json"))
                data = read(f) if f.exists() else None
                row["answer_sha256"].append(
                    hashlib.sha256(data).hexdigest() if data is not None else None)
                answers.append(data)
            if None in answers:
                row["status"] = "missing"
            else:
                scores = matrix(task, run / "private" / p["id"], answers, args.timeout)
                row.update(matrix=scores, status=classify(p["kind"], scores),
                           same_bytes=answers[0] == answers[1])
        except (AuditError, ValueError, OSError, RecursionError) as exc:
            row["error"] = str(exc)
        counts[p["kind"]][row["status"]] += 1
        rows.append(row)
    write_json(out / "pairs.json", {"schema": 1, "digest": args.digest,
                                    "evidence": "unverified_archive",
                                    "counts": counts, "pairs": rows})
    print(dict(counts))
    return 2 if any(r["status"] == "error" for r in rows) else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--timeout", default=60, type=int)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--cases", type=Path, action="append", required=True)
    prep.add_argument("--media-repo", type=Path, action="append", default=[])
    run = sub.add_parser("score")
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--digest", required=True)
    run.add_argument("--answers", type=Path, required=True)
    args = parser.parse_args(argv)
    require(args.timeout > 0, "nonpositive timeout")
    out, repo = args.out.resolve(), args.repo.resolve()
    protected = [repo / "tasks"]
    if args.action == "prepare":
        protected.extend(p.resolve() / "tasks" for p in args.media_repo)
    else:
        a, b = args.answers, args.run_dir
        require(all(x.is_dir() and not x.is_symlink() for x in (a, b)), "bad run or answers")
        a, b = a.resolve(), b.resolve()
        require(not a.is_relative_to(b) and not b.is_relative_to(a), "overlapping archives")
        protected.extend([a, b])
    require(not any(out.is_relative_to(p) for p in protected), "unsafe output directory")
    # A failed preflight must never leave a partial directory for the solver.
    require(not os.path.lexists(args.out), "output must not exist")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as stage:
        result = (prepare if args.action == "prepare" else score)(args, repo, Path(stage))
        Path(stage).rename(out)
    return result


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (AuditError, KeyError, TypeError, ValueError, OSError, RecursionError) as error:
        sys.exit(f"pair audit error: {error}")
