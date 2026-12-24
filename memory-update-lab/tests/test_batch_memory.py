"""Batch boundaries, frozen state, one edit per group and interrupted text updates."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from memory.batch_memory import clip_groups, commit_group, evaluate_group
from inference.constrained_output import Prefix
from inference.inference_options import InferenceOptions
from memory.memory_pipeline import COVERAGE, Memory, empty_memory
from evaluation.summarize_vsr import audit_batches, stage_times, summarize


def stream(n):
    for start in range(0, n, 64):
        yield start, [None] * min(64, n-start), 1


def times(rows):
    return dict(batch_size=rows, vision_encode_s=0.0, setup_s=1, prepare_s=1,
                generate_decode_s=1, retry_s=0, validation_s=0)


class FakeVLM:
    options = InferenceOptions(quantization="bf16")

    def count_tokens(self, memory):
        return len(json.dumps(memory))

    def __init__(self):
        self.visual, self.edits = [], []
        self.fail = False

    def evaluate_clips(self, group, memory):
        self.visual.append((len(group), memory["global_summary"]))
        return [dict(coverage="FULLY_COVERED" if memory["scenes"] else "NOT_COVERED",
                     feedback="Seen.", evidence=[dict(frame=start, fact="cup on table")])
                for start, _, _ in group], times(len(group))

    def ask(self, instruction, data, *, template, validate, evidence_frames):
        self.edits.append(data)
        if self.fail:
            raise ValueError("Text stage failed")
        self.last_timing = times(1)
        if data["memory"]["scenes"]:
            return validate(dict(coverage="FULLY_COVERED", reason="same"))
        return validate(dict(coverage="NOT_COVERED", reason="new", global_summary="table",
                             scenes={"room":dict(events=[dict(id="e0", start_frame=data["start"],
                                     end_frame=max(evidence_frames),event="A table is visible.")])}))


class GroupTest(unittest.TestCase):
    def test_v3_changes_editor_prompt_without_changing_frozen_batch(self):
        from memory import videoledger_prompts
        from memory.batch_memory import OPTIMIZER_PROMPT
        calls = []
        for version in ("v2", "v3"):
            model = FakeVLM()
            model.prompt_version = version
            memory = Memory()
            pending = evaluate_group(model, memory, list(stream(256)))
            with patch.object(model, "ask", wraps=model.ask) as invocation:
                commit_group(model, memory, pending)
                invocation.assert_called_once()
                calls.append(invocation.call_args.args)
        self.assertTrue(calls[0][0].startswith(OPTIMIZER_PROMPT))
        self.assertTrue(calls[1][0].startswith(videoledger_prompts.EDITOR))
        self.assertEqual(calls[0][1], calls[1][1])
        self.assertEqual(len(calls[1][1]["vlgrads"]), 4)

    def test_initial_coverage_for_every_clip_and_batch(self):
        for start in (0, 64, 128, 192):
            for label in COVERAGE:
                for schema in ("gradient", "decision"):
                    data = dict(schema=schema, start=start, end=start+63, memory=empty_memory())
                    head = '{"coverage":"' + label + '"'
                    self.assertEqual(Prefix(data).accept(head), label == "NOT_COVERED")
                    data["memory"]["scenes"]["room"] = dict(events=[])
                    self.assertTrue(Prefix(data).accept(head))

    def test_bad_initial_feedback_never_commits_even_on_resume(self):
        model = FakeVLM()
        memory = Memory()
        pending = evaluate_group(model, memory, list(stream(256)))
        pending["clips"][2]["coverage"] = "PARTIALLY_COVERED"
        with self.assertRaisesRegex(ValueError, "NOT_COVERED"):
            commit_group(model, memory, pending)
        self.assertFalse(model.edits)
        for label in set(COVERAGE) - {"NOT_COVERED"}:
            with self.assertRaisesRegex(ValueError, "NOT_COVERED"):
                memory.update(dict(coverage=label, reason="test"), 0, 255)
        self.assertEqual(memory.data, empty_memory())

    def test_partial_groups_and_short_last_clip(self):
        groups = list(clip_groups(stream(665), 4))
        self.assertEqual([len(g) for g in groups], [1,4,4,2])
        self.assertEqual(len(groups[-1][-1][1]), 25)
        self.assertEqual(list(clip_groups([], 4)), [])
        with self.assertRaises(ValueError):
            InferenceOptions(batch_size=0)

    def test_first_commit_and_subtitles_even_on_covered_clip(self):
        model, memory = FakeVLM(), Memory()
        def video():
            for start, _, seconds in stream(285):
                if start:
                    self.assertEqual(memory.data["global_summary"], "table")
                cue = dict(start_s=start, end_s=start+.1, text="line " + str(start))
                images = [SimpleNamespace(info={"subtitle_cues": [cue]})]
                images.extend(SimpleNamespace(info={"subtitle_cues": []}) for _ in range(min(64, 285-start)-1))
                yield start, images, seconds

        with patch.object(model, "evaluate_clips", wraps=model.evaluate_clips) as visual:
            for group in clip_groups(video(), 4):
                pending = evaluate_group(model, memory, group)
                self.assertNotIn("subtitles", visual.call_args.args[1])
                batch = commit_group(model, memory, json.loads(json.dumps(pending)))
                self.assertNotIn("subtitles", model.edits[-1]["memory"])
                self.assertEqual(batch["subtitle_count"], len(group))
                if batch["start"] == 0:
                    self.assertEqual(batch["summary_update"], "table")
                    self.assertEqual(len(memory.data["subtitles"]), 1)
        self.assertEqual(model.visual, [(1,""),(4,"table")])
        self.assertEqual(batch["outcome"], "skipped")
        self.assertEqual([s["cues"][0]["start_s"] for s in memory.data["subtitles"]], [0,64,128,192,256])
        self.assertEqual(batch["compression"]["after_tokens"], model.count_tokens(model.edits[-1]["memory"]))

    def test_clip_evidence_is_local_even_when_covered(self):
        data = dict(schema="gradient", start=64, end=127, memory={"scenes":{"room":{"events":[]}}})
        row = dict(coverage="FULLY_COVERED", feedback="revisit", evidence=[dict(frame=87, fact="back on table")])
        p = Prefix(data)
        self.assertFalse(p.accept(json.dumps(dict(row,evidence=[]))))
        self.assertFalse(p.accept(json.dumps(row).replace("87", "63")))
        self.assertTrue(p.accept(json.dumps(row)))
        self.assertEqual(p.mode, "done")
        data.update(schema="decision", evidence_frames={87})
        patch_text = dict(coverage="PARTIALLY_COVERED",reason="moved",global_summary="",
                          change_log=[dict(frame=87, change="returned")],scenes={})
        self.assertFalse(Prefix(data).accept(json.dumps(patch_text).replace("87", "86")))
        self.assertTrue(Prefix(data).accept(json.dumps(patch_text)))

    def test_dropped_feedback_cannot_reach_optimizer(self):
        m = FakeVLM()
        m.evaluate_clips = lambda group, memory: ([], {})
        with self.assertRaisesRegex(ValueError, "one feedback"):
            evaluate_group(m, Memory(), list(stream(256)))
        self.assertFalse(m.edits)


@unittest.skipUnless(all(find_spec(p) for p in ("cv2", "torch", "PIL", "transformers")), "requires VLM environment")
class StreamTest(unittest.TestCase):
    def run_video(self, model, path, n, resume=None):
        from evaluation import vsr_smoke
        with patch.object(vsr_smoke, "read_clips", return_value=stream(n)), redirect_stdout(StringIO()):
            return vsr_smoke.observe_video(path.with_name("0.mp4"), model, path, resume)

    def test_frozen_history_and_tail(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"0.partial.json"
            model = FakeVLM()
            mem, clips, batches = self.run_video(model, path, 665)
            self.assertEqual(model.visual, [(1,""),(4,"table"),(4,"table"),(2,"table")])
            self.assertEqual(len(model.edits), 4)
            self.assertEqual([b["size"] for b in batches], [1,4,4,2])
            self.assertEqual([b["outcome"] for b in batches], ["committed","skipped","skipped","skipped"])
            self.assertEqual([g["start"] for g in model.edits[1]["vlgrads"]], [64,128,192,256])
            self.assertEqual(model.edits[0]["memory"], empty_memory())
            self.assertEqual(mem.last_frame, 664)
            saved = json.loads(path.read_text())
            self.assertIsNone(saved["pending_batch"])
            summary = summarize(path.parent, [(path.with_name("0.mp4"), 665)])
            self.assertEqual((summary["clips_completed"], summary["batches_completed"]), (11, 4))
            t = stage_times(dict(saved, qa_timing=times(1)))
            self.assertEqual(t["generation_s"], 8)
            self.assertEqual(t["read_s"], 11)
            self.assertAlmostEqual(t["update_s"], 24+t["local_write_s"])
            saved["batches"][0]["size"] = 2
            with self.assertRaises(ValueError):
                audit_batches(saved, 665)

    def test_optimizer_failure_and_snapshot_resume(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"0.partial.json"
            model = FakeVLM()
            model.fail = True
            with self.assertRaisesRegex(ValueError, "Text stage failed"):
                self.run_video(model, path, 257)
            snapshot = json.loads(path.read_text())
            self.assertEqual(snapshot["last_frame"], -1)
            self.assertEqual(snapshot["memory"], empty_memory())
            self.assertEqual(len(snapshot["pending_batch"]["clips"]), 1)
            model = FakeVLM()
            mem, clips, batches = self.run_video(model, path, 257, path)
            self.assertEqual(model.visual, [(4, "table")])
            self.assertEqual([b["size"] for b in batches], [1,4])
            self.assertEqual(mem.last_frame, 256)
            self.assertEqual(len(clips), 5)
            model = FakeVLM()
            self.run_video(model, path, 257, path)
            self.assertFalse(model.edits or model.visual)
