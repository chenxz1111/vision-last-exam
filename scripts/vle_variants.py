"""Prepare solver-visible VLE inputs, with manifests outside the solver tree."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from vle_inputs import AuditError, checksum, files_under, implementation_id, verifier_id, write_json


class Inapplicable(AuditError):
    """This intervention has no target on the supplied input."""


def prepare(args, records, head):
    results = []
    implementation = implementation_id()
    for task, paths in records:
        name = task["task"]
        source = args.repo / "tasks" / name
        fingerprint = verifier_id(source)
        for variant in dict.fromkeys(args.variant):
            root = args.out / name / variant
            root.mkdir(parents=True)
            manifest = {"schema": 1, "task": name, "variant": variant, "git_head": head,
                        "implementation_sha256": implementation, "shuffle_block": args.shuffle_block,
                        "verifier_sha256": fingerprint, "seed": args.seed, "factor": args.factor,
                        "instruction_sha256": task["instruction_sha256"], "edits": []}
            try:
                # Only publish the blind input directory if every transformation succeeds.
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    dest = Path(tmp) / "input"
                    workspace = dest / "workspace"
                    workspace.mkdir(parents=True)
                    shutil.copyfile(source / "instruction.md", dest / "instruction.md")
                    if variant != "prompt":
                        render(task, paths, workspace, manifest)
                    manifest["inputs"] = files_under(dest)
                    if manifest["inputs"]["instruction.md"] != task["instruction_sha256"]:
                        raise AuditError("instruction changed during preparation")
                    dest.rename(root / "input")
                    manifest["status"] = "ready"
            except Inapplicable as exc:
                manifest.update(status="not_applicable", reason=str(exc))
            except (AuditError, OSError, ValueError, KeyError, ZeroDivisionError, ImportError,
                    subprocess.SubprocessError) as exc:
                manifest.update(status="error", reason=str(exc))
            write_json(root / "manifest.json", manifest)
            results.append({"task": name, "variant": variant, "status": manifest["status"],
                            "manifest_sha256": checksum(root / "manifest.json")})
    counts = Counter(row["status"] for row in results)
    write_json(args.out / "prepared.json", {"schema": 1, "statuses": dict(counts), "runs": results})
    print(json.dumps(dict(counts)))
    return 2 if counts["error"] else 0


def render(task, paths, workspace, manifest):
    variant = manifest["variant"]
    if not task["complete"] or "unknown" in task["counts"]:
        raise AuditError("missing, changed or unsupported asset. Check inventory.json")
    video = task["counts"].get("video", 0)
    images = [a["name"] for a in task["assets"] if a["type"] == "image"]
    endpoint = variant in ("first", "last")
    if variant == "shuffle" and not video:
        raise Inapplicable("no video stream to shuffle")
    if endpoint and not video and len(images) < 2:
        raise Inapplicable("fewer than two stills and no video")
    if variant in ("lowres", "sparse", "roundtrip", "audio_only") and not (images or video):
        raise Inapplicable("no visual inputs")
    has_audio = bool(task["counts"].get("audio"))
    has_visual = bool(images)
    changed = False
    for info in task["assets"]:
        name, kind = info["name"], info["type"]
        src, dst = paths[name], workspace / name
        edit = {"name": name, "source_sha256": info["sha256"], "operation": "copy"}
        manifest["edits"].append(edit)
        if kind == "audio" and variant in ("audio_only", "mute"):
            require_single(read_streams(src, "wav", count=True), "audio")
        if kind == "image" and variant == "audio_only":
            edit["operation"] = "omit"
        elif kind == "audio" and (endpoint or variant == "mute"):
            edit["operation"] = "omit"
        elif kind == "image" and endpoint and not video and name != images[0 if variant == "first" else -1]:
            edit["operation"] = "omit"
        elif kind == "video" and variant != "original":
            movie(src, dst, manifest, edit)
            has_audio |= bool(edit.get("audio_out"))
            has_visual |= edit["operation"] != "omit"
        elif kind == "image" and variant in ("lowres", "sparse", "roundtrip"):
            from PIL import Image
            dst.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(src) as img:
                if img.mode not in ("RGB", "L", "P", "RGBA", "LA") or img.getexif().get(274, 1) != 1:
                    raise AuditError(f"unsupported image depth or orientation on {name}")
                if getattr(img, "is_animated", False):
                    raise AuditError(f"animated image unsupported: {name}")
                frame = img.convert("RGBA" if img.mode in ("RGBA", "LA") or "transparency" in img.info else "RGB")
                frame.info.clear()
                pixels(frame, variant, manifest["factor"]).save(dst, quality=95)
            edit.update(operation=variant, pillow=Image.__version__)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        if edit["operation"] == "copy" and checksum(dst) != info["sha256"]:
            raise AuditError(f"copy differs from inventoried file: {name}")
        changed |= edit["operation"] != "copy"
    if variant == "mute" and not has_visual:
        raise Inapplicable("no visual inputs")
    if variant == "audio_only" and not has_audio:
        raise Inapplicable("no audio inputs")
    if variant != "original" and not changed:
        raise Inapplicable("no applicable stream for this operation")


def pixels(img, variant, factor):
    from PIL import Image
    if variant == "roundtrip":
        return img
    if variant == "lowres":
        small = tuple(max(1, s // factor) for s in img.size)
        return img.resize(small, Image.Resampling.BOX).resize(img.size, Image.Resampling.NEAREST)
    # Retain the top left pixel in each block, including partial edge blocks.
    import numpy as np
    arr = np.asarray(img)
    return Image.fromarray(arr[::factor, ::factor].repeat(factor, 0).repeat(factor, 1)
                           [:img.height, :img.width])


def binary(name):
    binary_path = os.getenv("VLE_" + name.upper()) or shutil.which(name)
    if not binary_path and name == "ffmpeg":
        import imageio_ffmpeg
        binary_path = imageio_ffmpeg.get_ffmpeg_exe()
    if not binary_path:
        raise AuditError(f"{name} is required")
    return binary_path


def read_streams(path, fmt="mov", *, count=False):
    command = [binary("ffprobe"), "-v", "error", "-show_streams", "-of", "json",
               "-protocol_whitelist", "file", "-f", fmt, path]
    if count:
        command.insert(1, "-count_packets")
    streams = json.loads(subprocess.check_output(command, timeout=60))["streams"]
    if count and any(int(s.get("nb_read_packets", 0)) < 1 for s in streams
                     if s["codec_type"] in ("audio", "video")):
        raise AuditError("empty media track")
    return streams


def require_single(streams, kind):
    if len(streams) != 1 or streams[0]["codec_type"] != kind:
        raise AuditError(f"expected exactly one {kind} stream and no other streams")
    return streams[0]


def probe(path):
    return video_info(read_streams(path))


def video_info(streams):
    video = [s for s in streams if s["codec_type"] == "video"]
    if len(video) != 1:
        raise AuditError("expected one video stream")
    stream = video[0]
    # FFmpeg autorotates decoded pixels. The legacy rotate tag uses the opposite
    # sign to the display matrix, which takes precedence when both are present.
    rotation = next((item["rotation"] for item in stream.get("side_data_list", [])
                     if "rotation" in item), -float(stream.get("tags", {}).get("rotate", 0)))
    if rotation % 90:
        raise AuditError("arbitrary display rotation requires a dedicated transform")
    stream["display_rotation"] = int(rotation) % 360
    return stream, sum(s["codec_type"] == "audio" for s in streams)


def display_size(stream):
    size = stream["width"], stream["height"]
    return size[::-1] if stream["display_rotation"] in (90, 270) else size


def check_timing(src, stream, rate):
    """A constant average frame rate can conceal missing or duplicated time stamps."""
    argv = [binary("ffprobe"), "-v", "error", "-select_streams", "v:0",
            "-show_packets", "-show_entries", "packet=pts", "-of", "json",
            "-protocol_whitelist", "file", "-f", "mov", src]
    packets = json.loads(subprocess.check_output(argv, timeout=90))["packets"]
    pts = sorted(int(packet["pts"]) for packet in packets if "pts" in packet)
    ticks = 1 / (rate * Fraction(stream["time_base"]))
    # Permit one track tick of rounding and B-frame packet reordering.
    if (not pts or len(pts) != len(packets) or len(set(pts)) != len(pts)
            or len(pts) != int(stream.get("nb_frames", len(pts)))
            or any(abs(value - pts[0] - i * ticks) > 1 for i, value in enumerate(pts))):
        raise AuditError("irregular video timestamps require separate handling")


def movie(src, dst, m, edit):
    variant = m["variant"]
    split = variant in ("audio_only", "mute")
    tracks = read_streams(src, count=split)
    if split and not any(s["codec_type"] == "video" for s in tracks):
        require_single(tracks, "audio")
        if variant == "mute":
            edit.update(operation="omit", audio_in=1, audio_out=0)
            return
        edit.update(audio_in=1, audio_out=1)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        return
    stream, audio = video_info(tracks)
    if variant == "audio_only" and not audio:
        edit.update(operation="omit", audio_in=0)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if variant == "mute" and not audio:
        shutil.copyfile(src, dst)
        return
    ff = binary("ffmpeg")
    edit.update(operation=variant, audio_in=audio, source_rotation=stream["display_rotation"],
                display_size=display_size(stream), ffmpeg=subprocess.check_output(
        [ff, "-version"], timeout=10, text=True).splitlines()[0])
    if split:
        selected = stream
        if variant == "audio_only":
            selected = require_single([s for s in tracks if s["codec_type"] == "audio"], "audio")
        kind = selected["codec_type"]
        timescale = str(Fraction(selected["time_base"]).denominator)
        subprocess.run([ff, "-v", "error", "-nostdin", "-copyts", "-protocol_whitelist", "file",
                        "-f", "mov", "-i", src, "-map", f"0:{kind[0]}:0", "-c", "copy",
                        "-map_metadata", "-1", "-map_chapters", "-1", "-avoid_negative_ts",
                        "disabled", "-movie_timescale", timescale, "-movflags", "+faststart", dst],
                       timeout=600, check=True)
        output = require_single(read_streams(dst, count=True), kind)
        if any(output[k] != selected[k] for k in ("codec_name", "nb_read_packets")):
            raise AuditError("stream copy changed codec or packet count")
        edit["packets"] = int(output["nb_read_packets"])
        if kind == "audio":
            edit["audio_out"] = 1
            return
        result, audio_out = video_info([output])
    else:
        transcode(src, dst, m, edit, stream, audio, ff)
        result, audio_out = probe(dst)
    expected_audio = 0 if variant in ("first", "last", "mute") else audio
    expected_rotation = stream["display_rotation"] if variant == "mute" else 0
    if (audio_out != expected_audio or display_size(result) != display_size(stream)
            or result["display_rotation"] != expected_rotation
            or int(result.get("nb_frames", -1)) != edit.get("frames_out", int(stream.get("nb_frames", -1)))):
        raise AuditError("transformed video failed stream checks")
    edit["audio_out"] = audio_out


@contextmanager
def pipe(command, **kwargs):
    """Always reap the codec process, including on a downstream encoder error."""
    proc = subprocess.Popen(command, **kwargs)
    try:
        yield proc
        if proc.stdin:
            proc.stdin.close()
        if proc.stdout:
            proc.stdout.close()
        if proc.wait(timeout=60):
            raise AuditError("FFmpeg stream processing failed")
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        if proc.stdout:
            proc.stdout.close()
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()


def shuffled(block, seed, offset):
    # Sort each group by a stable key. Avoid the identity permutation for n > 1.
    order = sorted(range(len(block)), key=lambda i: hashlib.sha256(
        f"{seed}:{offset + i}".encode()).digest())
    if order == list(range(len(block))) and len(block) > 1:
        order = order[1:] + order[:1]
    return order


def flush_block(block, m, seen, writer, order_hash):
    offset = seen - len(block)
    for i in shuffled(block, m["seed"], offset):
        writer.stdin.write(block[i])
        order_hash.update((offset + i).to_bytes(8, "big"))
    count = len(block)
    block.clear()
    return count


@lru_cache(maxsize=4)
def passthrough_args(ff):
    """Keep one RGB frame per input frame, including at irregular timestamps."""
    help_text = subprocess.check_output([ff, "-hide_banner", "-h", "long"], timeout=10)
    options = {line.split()[0].split(b"[")[0] for line in help_text.splitlines() if line.startswith(b"-")}
    if b"-fps_mode" in options:
        return "-fps_mode", "passthrough"
    if b"-vsync" in options:
        return "-vsync", "0"
    raise AuditError("FFmpeg lacks a frame passthrough option")


def transcode(src, dst, m, edit, stream, audio, ff):
    """Bound memory to a short group of RGB frames. Never decode a whole movie into RAM."""
    from PIL import Image
    w, h = display_size(stream)
    variant = m["variant"]
    endpoint = variant in ("first", "last")
    rate = Fraction(stream["r_frame_rate"] if endpoint else stream["avg_frame_rate"])
    if rate <= 0 or (not endpoint and Fraction(stream["r_frame_rate"]) != rate):
        raise AuditError("requires constant frame rate")
    if not endpoint and audio and abs(float(stream.get("start_time", 0))) > 1e-6:
        raise AuditError("nonzero video start may affect AV alignment")
    if not endpoint:
        check_timing(src, stream, rate)
    base = [ff, "-v", "error", "-nostdin", "-threads", "1"]
    local = ["-protocol_whitelist", "file", "-f", "mov", "-i", src]
    decode = [*base, *local, "-map", "0:v:0", *passthrough_args(ff), "-pix_fmt", "rgb24"]
    if variant == "first":
        decode += ["-frames:v", "1"]
    decode += ["-f", "rawvideo", "pipe:1"]
    encode = [*base, "-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", f"{w}x{h}",
              "-framerate", str(rate), "-i", "pipe:0"]
    if audio and not endpoint:
        encode += [*local, "-map", "0:v:0", "-map", "1:a", "-c:a", "copy"]
    else:
        encode += ["-map", "0:v:0", "-an"]
    encode += ["-map_metadata", "-1", "-map_chapters", "-1", "-c:v", "libx264rgb",
               "-crf", "0", "-threads", "1", "-preset", "veryfast", dst]
    size = w * h * 3
    seen, written, block = 0, 0, []
    order_hash = hashlib.sha256()
    with pipe(decode, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as reader, \
            pipe(encode, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL) as writer:
        while raw := reader.stdout.read(size):
            if len(raw) != size:
                raise AuditError("short decoded video frame")
            seen += 1
            if endpoint:
                block = [raw]
            elif variant == "shuffle":
                block.append(raw)
                if len(block) == m["shuffle_block"]:
                    written += flush_block(block, m, seen, writer, order_hash)
            else:
                frame = Image.frombytes("RGB", (w, h), raw)
                writer.stdin.write(pixels(frame, variant, m["factor"]).tobytes())
                written += 1
        if not seen:
            raise AuditError("no decoded frames")
        if variant != "first" and int(stream.get("nb_frames", seen)) != seen:
            raise AuditError("decoded frame count differs from container")
        written += flush_block(block, m, seen, writer, order_hash)
    if variant == "shuffle":
        edit.update(block_size=m["shuffle_block"], order_sha256=order_hash.hexdigest())
        if seen == 1:
            edit["operation"] = "copy"
            shutil.copyfile(src, dst)
    edit.update(frames_decoded=seen, frames_out=written, fps=str(rate), pillow=Image.__version__)
