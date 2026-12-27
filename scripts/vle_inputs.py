"""Read VLE metadata and identify immutable task inputs, including sparse checkouts."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib
from collections import Counter

TYPES = {".mp4": "video", ".jpg": "image", ".jpeg": "image", ".png": "image",
         ".wav": "audio", ".json": "data", ".csv": "data"}
VARIANTS = ("original", "prompt", "first", "last", "lowres", "sparse", "mute",
            "audio_only", "shuffle", "roundtrip")


class AuditError(Exception):
    """Do not interpret an infrastructure or input error as a failed prediction."""


def regular(path):
    if path.is_symlink() or not path.is_file():
        raise AuditError(f"expected a regular file: {path.name}")
    return path


def checksum(path):
    with regular(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def implementation_id():
    root = Path(__file__).resolve().parent
    scripts = ("vle_inputs.py", "vle_shortcuts.py", "vle_variants.py")
    return hashlib.sha256("".join(checksum(root / name) for name in scripts).encode()).hexdigest()


def task_names(repo, selected):
    names = sorted(set(selected or (p.parent.name for p in (repo / "tasks").glob("*/task.toml"))))
    if not names or (repo / "tasks").is_symlink():
        raise AuditError("no tasks, or tasks directory is a symlink")
    for name in names:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise AuditError("invalid task ID")
        task = repo / "tasks" / name
        if task.is_symlink() or not (task / "task.toml").is_file():
            raise AuditError(f"task not found: {name}")
    return names


def git_media(repo):
    """Read paths and blob IDs only. Never request blobs from a partial-clone remote."""
    if not (repo / ".git").exists():
        return None, {}
    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args],
                                       env={**os.environ, "GIT_NO_LAZY_FETCH": "1"})

    head = git("rev-parse", "HEAD").decode().strip()
    index = {}
    for line in git("ls-tree", "-rz", head, "--", "tasks").split(b"\0"):
        if not line:
            continue
        meta, raw = line.split(b"\t", 1)
        path = Path(os.fsdecode(raw))
        if path.parts[2:4] == ("environment", "assets") and len(path.parts) >= 5:
            mode, kind, oid = meta.decode().split()
            if kind != "blob" or mode not in ("100644", "100755"):
                raise AuditError(f"non-regular tracked asset: {path}")
            index.setdefault(path.parts[1], {})[Path(*path.parts[4:]).as_posix()] = oid
    return head, index


def public_path(root, relative):
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise AuditError(f"symlink in path: {relative}")
    return path


def file_identity(path, oid):
    size = regular(path).stat().st_size
    sha = hashlib.sha256()
    if oid:
        blob = hashlib.new("sha1" if len(oid) == 40 else "sha256")
        blob.update(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        if stream.read(50).startswith(b"version https://git-lfs.github.com/spec/"):
            return {"status": "lfs_pointer"}
        stream.seek(0)
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
            if oid:
                blob.update(chunk)
    status = "mismatch" if oid and blob.hexdigest() != oid else "local"
    return {"status": status, "bytes": size, "sha256": sha.hexdigest()}


def describe(repo, name, index, media_roots):
    task = repo / "tasks" / name
    metadata = tomllib.loads(regular(task / "task.toml").read_text("utf-8")).get("metadata", {})
    base = Path("tasks", name, "environment", "assets")
    assets = public_path(repo, base)
    expected = index.get(name)
    if expected is None:
        expected = {p.relative_to(assets).as_posix(): None for p in assets.rglob("*")
                    if p.is_file() or p.is_symlink()}
    files, paths = [], {}
    for rel, oid in sorted(expected.items()):
        relative = Path(rel)
        if (relative.is_absolute() or any(s.startswith(".") for s in relative.parts)
                or relative.name.lower() in {"answer.json", "gt.json", "reward.txt"}):
            raise AuditError(f"unexpected input name: {rel}")
        item = {"name": rel, "type": TYPES.get(relative.suffix.lower(), "unknown"),
                "git_blob": oid, "status": "absent"}
        # Only a matching blob may fill a gap left by sparse checkout.
        for root in [repo, *media_roots] if oid else [repo]:
            path = public_path(root, base / relative)
            if path.exists():
                item.update(file_identity(path, oid))
                if item["status"] == "local":
                    paths[rel] = path
                break
        files.append(item)
    counts = Counter(f["type"] for f in files)
    local = len(paths)
    rec = {"task": name, "modality": metadata.get("modality"), "domain": metadata.get("domain"),
           "instruction_sha256": checksum(task / "instruction.md"),
           "assets": files, "counts": dict(counts), "total": len(files), "local": local,
           "complete": bool(files) and local == len(files)}
    return rec, paths


def inventory(out, records, head):
    counts = Counter(a["type"] for t in records for a in t["assets"])
    summary = {"task_count": len(records), "complete_tasks": sum(t["complete"] for t in records),
               "assets": sum(counts.values()), "local_assets": sum(t["local"] for t in records),
               "by_type": dict(counts), "by_modality": dict(Counter(t["modality"] for t in records))}
    write_json(out / "inventory.json", {"schema": 1, "git_head": head, "summary": summary,
                                         "tasks": records})
    fields = ["task", "modality", "domain", "total", "local", "complete"]
    types = ["image", "video", "audio", "data", "unknown"]
    with (out / "inventory.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields + types)
        writer.writeheader()
        for task in records:
            writer.writerow({**{key: task[key] for key in fields},
                             **{key: task["counts"].get(key, 0) for key in types}})
    return summary


def files_under(root):
    """Fingerprint regular files. Refuse symlinks at all levels."""
    if not root.is_dir() or root.is_symlink():
        raise AuditError("missing or linked directory")
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise AuditError("linked file in audit tree")
        if not path.is_dir():
            result[path.relative_to(root).as_posix()] = checksum(path)
    return result


def verifier_id(task):
    files = files_under(task / "tests")
    kept = {name: digest for name, digest in files.items()
            if "__pycache__" not in Path(name).parts and not name.endswith(".pyc")}
    if "test.sh" not in kept:
        raise AuditError("no original tests/test.sh")
    return hashlib.sha256(json.dumps(kept, sort_keys=True).encode()).hexdigest()
