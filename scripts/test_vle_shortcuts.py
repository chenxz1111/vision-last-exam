"""Synthetic fixtures only. Run python3 -m unittest discover -s scripts -p test_vle_shortcuts.py."""
from __future__ import annotations

from contextlib import redirect_stdout
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import wave
from unittest.mock import patch

from vle_inputs import AuditError, VARIANTS, checksum, describe, files_under, task_names
from vle_shortcuts import grade, main, modality_summary
from vle_variants import (binary, check_timing, display_size, passthrough_args, pixels, probe,
                          require_single, shuffled)

try:
    from PIL import Image
    import numpy as np
except ImportError:
    Image = None

GOOD = b'{"a":0,"a":1}\n'
NAME = "demo-001"


class AuditTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.repo = self.root / "repo"
        self.task = self.repo / "tasks" / NAME
        self.media = self.task / "environment/assets"
        self.media.mkdir(parents=True)
        (self.task / "instruction.md").write_text("Describe the image.")
        (self.task / "task.toml").write_text('[metadata]\nmodality="multi_image"\n')
        self.tests = self.task / "tests"
        self.tests.mkdir()
        self.verifier = self.tests / "test.sh"
        self.verifier.write_text("""set -eu
test "$VLE_PRED_FILE" = "$VLE_WORKSPACE_DIR/answer.json"
test -z "${VLE_TRIAL_SECRET:-}"
score=0
if printf '%s\\n' '{"a":0,"a":1}' | cmp -s - "$VLE_PRED_FILE"; then score=1; fi
echo "$score" > "$VLE_LOG_DIR/reward.txt"
echo "{\\"reward\\":$score}" > "$VLE_LOG_DIR/report.json"
""")
        self.run_dir = self.root / "prepared"
        self.answers = self.root / "answers"
        self.results = self.root / "results"
        self.results_path = self.results / "scores.json"

    def cli(self, action, dest, *args):
        with redirect_stdout(io.StringIO()):
            return main([action, "--repo", str(self.repo), "--out", str(dest), *args])

    def prepare(self, *variants, seed=0, dest=None):
        opts = [item for v in variants for item in ("--variant", v)]
        return self.cli("prepare", dest or self.run_dir, "--task", NAME, "--seed", str(seed), *opts)

    def score(self, *args):
        return self.cli("score", self.results, "--answers", str(self.answers), *args)

    def answer(self, variant, data):
        dest = self.answers / NAME / variant
        dest.mkdir(parents=True)
        (dest / "answer.json").write_bytes(data)

    def case(self, variant):
        return self.run_dir / NAME / variant

    def test_all_modality_profiles_are_disjoint_and_order_independent(self):
        rows = []
        for i in range(8):
            for variant, bit in zip(("original", "audio_only", "mute"), format(i, "03b")):
                rows.append(dict(task=str(i), variant=variant, reward=int(bit), status="graded"))
        rows.append(dict(task="0", variant="prompt", reward=1, status="graded"))
        result = modality_summary(rows)
        self.assertEqual(result, modality_summary(reversed(rows)))
        self.assertEqual(result["complete"], 8)
        self.assertEqual(result["incomplete"], {})
        self.assertEqual(result["profiles"], {format(i, "03b"): 1 for i in range(8)})
        self.assertEqual(result["passing_original"], 4)
        self.assertEqual(result["retained_on_either"], 3)
        self.assertEqual(result["retained_on_both"], 1)
        self.assertEqual(result["reduced_only"], 3)

    def test_partial_triples_cannot_convert_to_zeroes(self):
        rows = [
            dict(task="a", variant="original", status="graded", reward=1),
            dict(task="a", variant="mute", status="missing", reward=None),
            dict(task="b", variant="audio_only", status="not_applicable", reward=None),
            dict(task="b", variant="original", status="error", reward=None),
        ]
        result = modality_summary(rows)
        self.assertEqual(result["complete"], 0)
        self.assertEqual(result["passing_original"], 0)
        self.assertEqual(result["incomplete"], {
            "a": {"audio_only": "not_requested", "mute": "missing"},
            "b": {"original": "error", "audio_only": "not_applicable", "mute": "not_requested"},
        })
        self.assertEqual(sum(result["profiles"].values()), 0)
        for bad in [rows[0], dict(rows[1], variant="audio_only", reward=0)]:
            with self.assertRaises(AuditError):
                modality_summary(rows + [bad])
        for reward in (None, 2, True, "1", 0.0):
            with self.assertRaises(AuditError):
                modality_summary([dict(rows[0], reward=reward)])

    def test_three_way_scoring_keeps_pairwise_results(self):
        self.answer("original", GOOD)
        self.answer("audio_only", GOOD)
        self.assertEqual(self.score("--variant", "original", "--variant", "audio_only",
                                    "--variant", "mute"), 0)
        scores = json.loads(self.results_path.read_text())
        self.assertEqual(scores["modality_comparison"]["complete"], 0)
        self.assertEqual(scores["modality_comparison"]["incomplete"][NAME], {"mute": "missing"})
        self.assertEqual(scores["by_variant"]["audio_only"]["paired_hits"], 1)
        self.answer("mute", b"{}")
        complete = self.root / "all"
        self.assertEqual(self.cli("score", complete, "--answers", str(self.answers)), 0)
        result = json.loads((complete / "scores.json").read_text())["modality_comparison"]
        self.assertEqual(result["profiles"]["110"], 1)
        self.assertEqual(result["retained_on_either"], 1)
        self.assertEqual(result["retained_on_both"], 0)

    def test_scan_without_decoding(self):
        (self.media / "x.mp4").write_bytes(b"placeholder")
        self.assertEqual(self.cli("scan", self.run_dir), 0)
        doc = json.loads((self.run_dir / "inventory.json").read_text())
        self.assertEqual(doc["summary"]["by_type"], {"video": 1})
        self.assertEqual(doc["tasks"][0]["assets"][0]["name"], "x.mp4")

    def test_requires_scope_and_new_directory(self):
        with self.assertRaises(AuditError):
            self.cli("prepare", self.run_dir, "--variant", "original")
        with self.assertRaises(AuditError):
            self.cli("prepare", self.run_dir, "--task", NAME)
        with self.assertRaises(AuditError):
            self.cli("scan", self.task / "out")
        with self.assertRaises(FileExistsError):
            self.cli("scan", self.repo)
        with self.assertRaises(AuditError):
            task_names(self.repo, ["../demo-001"])

    def test_sparse_matching_blob_only(self):
        source = self.root / "source"
        path = source / self.media.relative_to(self.repo) / "a.jpg"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"test")
        index = {NAME: {"a.jpg": hashlib.sha1(b"blob 4\0test").hexdigest()}}
        rec, files = describe(self.repo, NAME, index, [source])
        self.assertTrue(rec["complete"])
        self.assertEqual(files["a.jpg"], path)
        path.write_bytes(b"edit")
        rec, files = describe(self.repo, NAME, index, [source])
        self.assertEqual(rec["assets"][0]["status"], "mismatch")
        self.assertFalse(files)
        path.write_bytes(b"version https://git-lfs.github.com/spec/v1")
        self.assertEqual(describe(self.repo, NAME, index, [source])[0]["assets"][0]["status"],
                         "lfs_pointer")

    def test_symlinks_and_reserved_names(self):
        dst = self.media / "t.jpg"
        dst.symlink_to(self.verifier)
        with self.assertRaises(AuditError):
            self.prepare("original")
        dst.unlink()
        (self.media / "answer.json").write_text("{}")
        with self.assertRaises(AuditError):
            describe(self.repo, NAME, {}, [])

    def test_prompt_even_if_media_missing(self):
        self.assertEqual(self.prepare("prompt", "original"), 2)
        self.assertEqual(set(files_under(self.case("prompt") / "input")), {"instruction.md"})
        self.assertFalse((self.case("original") / "input").exists())

    def test_prompt_rejects_directory_name_leaks(self):
        self.prepare("prompt")
        self.answer("prompt", GOOD)
        (self.case("prompt") / "input/workspace/hidden-hint").mkdir()
        self.assertEqual(self.score("--run-dir", str(self.run_dir)), 2)
        report = json.loads(self.results_path.read_text())
        self.assertEqual(report["by_variant"]["prompt"]["statuses"], {"error": 1})
        self.assertFalse(report["by_variant"]["prompt"]["zeroes_by_evidence"])

    def test_prompt_hit_visible_without_passing_original(self):
        self.answer("original", b"wrong")
        self.answer("prompt", GOOD)
        self.assertEqual(self.score(), 0)
        report = json.loads(self.results_path.read_text())
        self.assertEqual(report["comparisons"], {"no_passing_control": 1})
        self.assertEqual(report["by_variant"]["prompt"], {
            "hits": 1, "statuses": {"graded": 1}, "zeroes_by_evidence": {},
            "paired": 0, "paired_hits": 0})

    def test_prompt_records_are_optional_and_self_reported(self):
        self.prepare("prompt")
        raw = b'{"a": 0}\n'
        self.answer("prompt", raw)
        path = self.answers / NAME / "prompt/prompt_run.json"
        record = dict(task=NAME, solver="fixture", completed=True, offline=True, kind="blind",
                      instruction_sha256=checksum(self.task / "instruction.md"),
                      answer_sha256=hashlib.sha256(raw).hexdigest())
        for i, (change, expected) in enumerate([
                (None, "no_record"), ({}, "reported_blind"), ({"kind": "probe"}, "reported_probe"),
                ({"kind": "guess"}, "reported_guess"), ({"answer_sha256": "stale"}, "invalid_record"),
                ({"instruction_sha256": "stale"}, "invalid_record"), ({"offline": 1}, "invalid_record"),
                ({"completed": False}, "invalid_record"), ({"task": "other"}, "invalid_record")]):
            if change is not None:
                path.write_text(json.dumps({**record, **change}))
            dest = self.root / str(i)
            self.assertEqual(self.cli("score", dest, "--answers", str(self.answers),
                                      "--run-dir", str(self.run_dir)), 0)
            report = json.loads((dest / "scores.json").read_text())
            self.assertEqual(report["by_variant"]["prompt"]["zeroes_by_evidence"], {expected: 1})
            self.assertEqual(report["evidence"], "unverified_archive")
        self.assertEqual(self.score(), 0)
        row = json.loads(self.results_path.read_text())["results"][0]
        self.assertEqual(row["prompt_evidence"], "no_manifest")

    def test_bad_prompt_record_cannot_override_a_grade(self):
        self.prepare("prompt")
        self.answer("prompt", b'{"a": 0}')
        path = self.answers / NAME / "prompt/prompt_run.json"
        path.write_text('{"kind":"blind","kind":"guess"}')
        for dest in (self.results, self.root / "linked"):
            if dest != self.results:
                path.unlink()
                path.symlink_to(self.verifier)
            self.assertEqual(self.cli("score", dest, "--answers", str(self.answers),
                                      "--run-dir", str(self.run_dir)), 0)
            row = json.loads((dest / "scores.json").read_text())["results"][0]
            self.assertEqual((row["prompt_evidence"], row["reward"]), ("invalid_record", 0))

    def test_malformed_and_empty_answers_are_not_blind_failures(self):
        self.prepare("prompt")
        self.answers.mkdir()
        for i, raw in enumerate((b"", b"{}", b"[ ]", b"null", b'{"k":1,"k":0}',
                                 b'{"nested":{"x":2," x ":1}}', b'{"k":NaN}', b'{"k":1e9999999999999999999999}')):
            folder = self.answers / NAME / "prompt"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "answer.json").write_bytes(raw)
            dest = self.root / str(i)
            self.assertEqual(self.cli("score", dest, "--answers", str(self.answers),
                                      "--run-dir", str(self.run_dir)), 0)
            row = json.loads((dest / "scores.json").read_text())["results"][0]
            self.assertEqual((row["prompt_evidence"], row["reward"]), ("inspect_answer", 0))

    def wav(self, path, samples=800):
        try:
            binary("ffprobe")
        except AuditError:
            self.skipTest("requires ffprobe")
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, 8000, 0, "NONE", "NONE"))
            f.writeframes(b"\x01\x00" * samples)

    def test_stills_and_external_audio(self):
        self.wav(self.media / "voice.wav")
        for name in ("a.jpg", "b.jpg", "hints.csv"):
            (self.media / name).write_text("test")
        self.assertEqual(self.prepare("first", "last", "mute", "shuffle"), 0)
        for variant, expected in [("first", ["a.jpg"]), ("last", ["b.jpg"]), ("mute", ["a.jpg", "b.jpg"])]:
            self.assertEqual(set(files_under(self.case(variant) / "input/workspace")),
                             set(expected + ["hints.csv"]))
        self.assertFalse((self.case("shuffle") / "input").exists())
        self.assertEqual(json.loads((self.case("shuffle") / "manifest.json").read_text())["status"],
                         "not_applicable")

    def test_audio_only_requires_both_modalities(self):
        for name in ("image.jpg", "audio.wav"):
            (self.media / name).write_bytes(b"x")
            dest = self.root / name
            self.assertEqual(self.prepare("audio_only", dest=dest), 0)
            case = dest / NAME / "audio_only"
            self.assertEqual(json.loads((case / "manifest.json").read_text())["status"], "not_applicable")
            self.assertFalse((case / "input").exists())
            (self.media / name).unlink()

    def test_reject_ambiguous_streams(self):
        audio, video = {"codec_type": "audio"}, {"codec_type": "video"}
        for tracks in ([], [video], [audio, audio], [audio, video], [audio, {"codec_type": "data"}]):
            with self.assertRaises(AuditError):
                require_single(tracks, "audio")

    def test_audio_only_and_mute_preserve_packets(self):
        try:
            ff, fp = binary("ffmpeg"), binary("ffprobe")
        except (ImportError, AuditError):
            self.skipTest("requires FFmpeg and ffprobe")
        (self.media / "clips").mkdir()
        sample = self.media / "clips/av.mp4"
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x48:r=24:d=1",
                        "-f", "lavfi", "-i", "sine=r=48000:d=1", "-c:v", "libx264rgb", "-c:a", "aac",
                        "-output_ts_offset", "2", "-movie_timescale", "48000", sample], check=True)
        subprocess.run([ff, "-v", "error", "-i", sample, "-an", "-c:v", "copy",
                        self.media / "silent.mp4", "-vn", self.media / "voice.wav"], check=True)
        (self.media / "still.jpg").write_bytes(b"x")
        (self.media / "notes.csv").write_bytes(b"test")
        self.assertEqual(self.prepare("audio_only", "mute"), 0)

        def packets(path, *selection):
            data = json.loads(subprocess.check_output([
                fp, "-v", "error", *selection, "-show_data_hash", "sha256", "-show_entries",
                "stream=codec_type,codec_name,time_base,extradata_hash:packet=pts,dts,duration,data_hash",
                "-of", "json", path]))
            self.assertGreater(data["packets"][0]["pts"], 0)
            self.assertTrue(data["packets"][0]["data_hash"])
            return data["streams"], data["packets"]

        for variant, track, kept in (("audio_only", "a", {"voice.wav"}),
                                     ("mute", "v", {"still.jpg", "silent.mp4"})):
            workspace = self.case(variant) / "input/workspace"
            self.assertEqual(set(files_under(workspace)), kept | {"clips/av.mp4", "notes.csv"})
            for name in kept | {"notes.csv"}:
                self.assertEqual(checksum(workspace / name), checksum(self.media / name))
            self.assertEqual(packets(sample, "-select_streams", track), packets(workspace / "clips/av.mp4"))

        sample.unlink()
        self.assertEqual(self.prepare("audio_only", dest=self.root / "sidecar"), 0)
        sidecar = self.root / "sidecar" / NAME / "audio_only/input/workspace"
        self.assertEqual(set(files_under(sidecar)), {"voice.wav", "notes.csv"})
        (self.media / "voice.wav").unlink()
        self.assertEqual(self.prepare("audio_only", dest=self.root / "silent"), 0)
        manifest = self.root / "silent" / NAME / "audio_only/manifest.json"
        self.assertEqual(json.loads(manifest.read_text())["status"], "not_applicable")
        (self.media / "silent.mp4").unlink()
        (self.media / "still.jpg").unlink()
        sample.write_bytes((self.case("audio_only") / "input/workspace/clips/av.mp4").read_bytes())
        self.assertEqual(self.prepare("audio_only", "mute", dest=self.root / "audio"), 0)
        for name in ("audio_only", "mute"):
            manifest = self.root / "audio" / NAME / name / "manifest.json"
            self.assertEqual(json.loads(manifest.read_text())["status"], "not_applicable")
        (self.media / "still.jpg").write_bytes(b"x")
        self.assertEqual(self.prepare("audio_only", "mute", dest=self.root / "mixed"), 0)
        for name, keep in (("mute", "still.jpg"), ("audio_only", "clips/av.mp4")):
            workspace = self.root / "mixed" / NAME / name / "input/workspace"
            self.assertEqual(set(files_under(workspace)), {keep, "notes.csv"})
            self.assertEqual((workspace / "clips").is_dir(), name == "audio_only")

    def test_header_only_audio_is_not_a_ready_input(self):
        self.wav(self.media / "sound.wav", samples=0)
        (self.media / "image.jpg").write_bytes(b"x")
        self.assertEqual(self.prepare("audio_only", "mute"), 2)
        for side in ("audio_only", "mute"):
            self.assertFalse((self.case(side) / "input").exists())

    def test_omitted_paths_leave_no_visible_directories(self):
        self.wav(self.media / "a/b/sound.wav")
        (self.media / "v").mkdir()
        (self.media / "v/image.jpg").write_bytes(b"x")
        self.assertEqual(self.prepare("original", "audio_only", "mute"), 0)
        for side, expected in (("audio_only", {"a"}), ("mute", {"v"})):
            workspace = self.case(side) / "input/workspace"
            self.assertEqual({p.name for p in workspace.iterdir()}, expected)
        for variant in ("original", "audio_only", "mute"):
            self.answer(variant, GOOD)
        (self.case("audio_only") / "input/workspace/a/b/hint").mkdir()
        (self.case("mute") / "input/hint").mkdir()
        self.assertEqual(self.score("--run-dir", str(self.run_dir)), 2)
        result = json.loads(self.results_path.read_text())
        self.assertEqual(result["statuses"], {"graded": 1, "error": 2})
        self.assertEqual(result["modality_comparison"]["complete"], 0)

    @patch.dict("os.environ", {"VLE_TRIAL_SECRET": "not-visible-to-the-verifier"})
    def test_byte_exact_score_with_missing_and_inapplicable(self):
        (self.media / "a.jpg").write_bytes(b"X")
        self.assertEqual(self.prepare("original", "prompt", "first", "last"), 0)
        self.answer("original", GOOD)
        self.assertEqual(self.score("--run-dir", str(self.run_dir)), 0)
        report = json.loads(self.results_path.read_text())
        self.assertEqual(report["statuses"], {"graded": 1, "missing": 1, "not_applicable": 2})
        self.assertEqual(report["results"][0]["reward"], 1)

    def test_archive_distinguishes_retention_and_drop(self):
        self.answer("original", GOOD)
        self.answer("prompt", GOOD)
        self.answer("last", b'{"a":1}\n')
        self.assertEqual(self.score(), 0)
        report = json.loads(self.results_path.read_text())
        self.assertEqual(report["evidence"], "unverified_archive")
        self.assertEqual(report["comparisons"], {"review_retained_score": 1, "score_drop": 1})
        self.assertTrue(report["results"][1]["same_bytes_as_control"])
        self.assertEqual(report["by_variant"]["prompt"]["paired_hits"], 1)
        self.assertEqual(report["by_variant"]["last"]["paired"], 1)
        self.assertEqual(report["by_variant"]["last"]["paired_hits"], 0)

    def test_no_submissions_still_records_every_planned_condition(self):
        (self.media / "a.jpg").write_bytes(b"X")
        self.prepare("original", "prompt")
        self.answers.mkdir()
        self.assertEqual(self.score("--run-dir", str(self.run_dir)), 0)
        report = json.loads(self.results_path.read_text())
        self.assertEqual(report["statuses"], {"missing": 2})
        self.assertTrue(all(r["reward"] is None for r in report["results"]))
        self.assertEqual(report["by_variant"]["prompt"]["zeroes_by_evidence"], {})

    def test_manifest_drift_cannot_hide_a_submission(self):
        self.prepare("prompt")
        path = self.case("prompt") / "manifest.json"
        data = json.loads(path.read_text())
        data["status"] = "not_applicable"
        path.write_text(json.dumps(data))
        self.answers.mkdir()
        self.assertEqual(self.score("--run-dir", str(self.run_dir)), 2)
        report = json.loads(self.results_path.read_text())
        self.assertEqual(report["results"][0]["error"], "manifest has changed")

    def test_keep_archives_separate_and_reject_symlinks(self):
        self.prepare("prompt")
        self.answers.mkdir()
        with self.assertRaises(AuditError):
            self.cli("score", self.answers / "report", "--answers", str(self.answers))
        with self.assertRaises(AuditError):
            self.cli("score", self.results, "--answers", str(self.run_dir / NAME),
                     "--run-dir", str(self.run_dir))
        (self.answers / NAME).symlink_to(self.run_dir / NAME)
        self.assertEqual(self.score("--run-dir", str(self.run_dir)), 2)
        report = json.loads(self.results_path.read_text())
        self.assertEqual(report["statuses"], {"error": 1})

    def test_unknown_answers_do_not_enter_bound_comparisons(self):
        self.prepare("prompt")
        self.answer("original", GOOD)
        self.answer("prompt", GOOD)
        self.assertEqual(self.score("--run-dir", str(self.run_dir)), 2)
        report = json.loads(self.results_path.read_text())
        self.assertEqual(report["statuses"], {"error": 1, "graded": 1})
        self.assertEqual(report["comparisons"], {"no_passing_control": 1})

    def test_changed_input_or_verifier_invalidates_binding(self):
        (self.media / "a.jpg").write_bytes(b"X")
        self.prepare("original", "prompt")
        self.answer("original", GOOD)
        self.answer("prompt", GOOD)
        (self.case("original") / "input/workspace/a.jpg").write_bytes(b"Y")
        self.assertEqual(self.score("--run-dir", str(self.run_dir)), 2)
        self.assertEqual(json.loads(self.results_path.read_text())["statuses"], {"graded": 1, "error": 1})
        (self.tests / "gt.json").write_text("{}")
        self.assertEqual(self.cli("score", self.root / "again", "--answers", str(self.answers),
                                  "--run-dir", str(self.run_dir)), 2)
        self.assertEqual(json.loads((self.root / "again/scores.json").read_text())["statuses"], {"error": 2})

    def test_competing_reward_file_is_an_error(self):
        with self.verifier.open("a") as f:
            f.write('echo "{}" > "$VLE_LOG_DIR/reward.json"\n')
        self.answer("prompt", GOOD)
        self.assertEqual(self.score(), 2)
        report = json.loads(self.results_path.read_text())
        self.assertIsNone(report["results"][0]["reward"])
        self.assertEqual(report["by_variant"]["prompt"]["hits"], 0)

    def test_verifier_errors_are_not_zeroes(self):
        for script in ("exit 1", "exit 0", "sleep 10",
                       """echo 0 > "$VLE_LOG_DIR/reward.txt"
echo '{"reward":1}' > "$VLE_LOG_DIR/report.json" """,
                       """echo nan > "$VLE_LOG_DIR/reward.txt"
echo '{}' > "$VLE_LOG_DIR/report.json" """):
            with self.subTest(script=script):
                self.verifier.write_text(script)
                with self.assertRaises(AuditError):
                    grade(self.task, GOOD, 1)

    def test_no_passing_original_or_codec_control(self):
        self.answer("original", GOOD)
        self.answer("roundtrip", b"wrong")
        self.answer("sparse", GOOD)
        self.assertEqual(self.score(), 0)
        report = json.loads(self.results_path.read_text())
        self.assertEqual(report["comparisons"], {"codec_control_unavailable": 1, "control_drop": 1})
        self.assertEqual(report["by_variant"]["sparse"], {
            "hits": 1, "statuses": {"graded": 1}, "paired": 0, "paired_hits": 0})

    def test_missing_roundtrip_prevents_spatial_comparison(self):
        self.answer("original", GOOD)
        self.answer("sparse", GOOD)
        self.assertEqual(self.score(), 0)
        report = json.loads(self.results_path.read_text())
        self.assertEqual(report["comparisons"], {"codec_control_unavailable": 1})

    def test_frame_passthrough_by_executable(self):
        self.addCleanup(passthrough_args.cache_clear)
        modern = b"-fps_mode[:stream_specifier] mode\n"
        old = b"-vsync value\n"
        with patch("subprocess.check_output", side_effect=[old, old + modern, modern, b""]) as help_call:
            self.assertEqual(passthrough_args("legacy"), ("-vsync", "0"))
            for name in ("both", "current", "both"):
                self.assertEqual(passthrough_args(name), ("-fps_mode", "passthrough"))
            self.assertEqual(help_call.call_count, 3)
            with self.assertRaises(AuditError):
                passthrough_args("unsupported")

    def test_irregular_presentation_times_despite_same_average(self):
        stream = {"time_base": "1/1000", "nb_frames": "4"}
        with patch("vle_variants.binary", return_value="ffprobe"), \
                patch("vle_variants.subprocess.check_output") as output:
            for pts in ([0, 60, 20, 40], [0, 22, 38, 60], [0, 20, 20, 60], [0, 20, 40, None]):
                packets = [{"pts": v} if v is not None else {} for v in pts]
                output.return_value = json.dumps({"packets": packets})
                if pts == [0, 60, 20, 40]:
                    check_timing("clip.mp4", stream, Fraction(50))
                else:
                    with self.assertRaises(AuditError):
                        check_timing("clip.mp4", stream, Fraction(50))

    def test_display_matrix_and_legacy_rotation(self):
        stream = {"codec_type": "video", "width": 1920, "height": 1080, "tags": {"rotate": "90"}}
        with patch("vle_variants.binary", return_value="ffprobe"), \
                patch("vle_variants.subprocess.check_output") as output:
            output.return_value = json.dumps({"streams": [stream]})
            rotated, _ = probe("input.mp4")
            self.assertEqual(display_size(rotated), (1080, 1920))
            self.assertEqual(rotated["display_rotation"], 270)
            stream["side_data_list"] = [{"rotation": -180}]
            output.return_value = json.dumps({"streams": [stream]})
            self.assertEqual(display_size(probe("input.mp4")[0]), (1920, 1080))
            stream["side_data_list"] = [{"rotation": 30}]
            output.return_value = json.dumps({"streams": [stream]})
            with self.assertRaises(AuditError):
                probe("input.mp4")

    @unittest.skipUnless(Image, "requires Pillow and NumPy")
    def test_odd_sized_sparse_images(self):
        sample = np.arange(13 * 19 * 3, dtype=np.uint8).reshape(13, 19, 3)
        image = Image.fromarray(sample)
        image.save(self.media / "original.png")
        self.assertEqual(self.prepare("sparse", "roundtrip", "lowres"), 0)
        with Image.open(self.case("sparse") / "input/workspace/original.png") as out:
            for y in range(13):
                for x in range(19):
                    self.assertEqual(out.getpixel((x, y)), image.getpixel((x // 8 * 8, y // 8 * 8)))
        self.assertTrue(np.array_equal(sample, np.asarray(pixels(image, "roundtrip", 8))))

    @unittest.skipUnless(Image, "requires Pillow and NumPy")
    def test_video_pixels_audio_and_permutation(self):
        try:
            ff = binary("ffmpeg")
            binary("ffprobe")
        except (ImportError, AuditError):
            self.skipTest("requires FFmpeg and ffprobe")
        sample = self.media / "original.mp4"
        subprocess.run([ff, "-loglevel", "error", "-f", "lavfi", "-i",
                        "testsrc=size=64x48:rate=11:duration=1", "-f", "lavfi",
                        "-i", "anullsrc=channel_layout=mono:sample_rate=8000:duration=1",
                        "-c:v", "libx264rgb", "-crf", "0", "-c:a", "aac", sample], check=True)
        self.assertEqual(self.prepare(*VARIANTS), 0)

        def read(path):
            data = subprocess.check_output([ff, "-loglevel", "error", "-i", path,
                                            "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
            return np.frombuffer(data, dtype=np.uint8).reshape(-1, 48, 64, 3)

        frames = read(sample)
        order = shuffled(frames[:8], 0, 0) + [8 + i for i in shuffled(frames[8:], 0, 8)]
        self.assertEqual(sorted(order), list(range(11)))
        self.assertNotEqual(order, list(range(11)))
        expected = {"first": frames[:1], "last": frames[-1:], "shuffle": frames[order],
                    "mute": frames, "roundtrip": frames}
        for key in ("lowres", "sparse"):
            expected[key] = np.stack([np.asarray(pixels(Image.fromarray(f), key, 8)) for f in frames])
        for key, target in expected.items():
            out = self.case(key) / "input/workspace/original.mp4"
            self.assertEqual(probe(out)[1], int(key not in ("first", "last", "mute")))
            self.assertTrue(np.array_equal(read(out), target), key)
        self.assertEqual(self.prepare("shuffle", dest=self.root / "rerun"), 0)
        self.assertEqual(files_under(self.case("shuffle") / "input"),
                         files_under(self.root / "rerun" / NAME / "shuffle/input"))
