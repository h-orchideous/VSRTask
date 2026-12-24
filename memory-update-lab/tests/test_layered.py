"""Regression checks for layered decisions and lossless scene-local subtitle associations."""

from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from evaluation.longvideobench import question_prompt
from inference.constrained_output import Prefix
from memory import layered, scene_timeline
from memory.batch_memory import commit_group, evaluate_group, validate_gradients
from memory.memory_pipeline import Memory, model_memory, semantic_memory
from tests.test_batch_memory import FakeVLM, times


def judgments(**labels):
    return dict.fromkeys(layered.LEVELS, "COVERED") | labels


def reviews(**labels):
    return {
        k: ("match in room: " + k if k.endswith("_basis") else judgments(**labels)[k])
        for k in layered.REVIEW_FIELDS
    }


def request(levels, coverage):
    return dict(
        evidence=[
            dict(frame=0, end_frame=0, fact="A person opens a bag.", context="A shelf on the left.")
        ],
        feedback="New activity in the same place.",
        layers=levels,
        coverage=coverage,
    )


class TestLayers(unittest.TestCase):
    def test_interval_dates_from_generation_through_commit_validation(self):
        req = dict(schema="gradient", memory=dict(scenes={}), start=10, end=25, layered=True)
        for intervals, valid in [
            ([(10, 25)], True), ([(11, 18), (19, 19), (23, 25)], True),
            ([(11, 18), (18, 21)], False), ([(19, 18)], False),
            ([(10, 26)], False), ([(10, 25), (25, 25)], False),
        ]:
            with self.subTest(intervals=intervals):
                obj = request(dict.fromkeys(layered.LEVELS, "GAP"), "NOT_COVERED")
                obj["evidence"] = [dict(frame=a, end_frame=b, fact="holds a cup", context="")
                                   for a, b in intervals]
                self.assertEqual(Prefix(req).accept(json.dumps(obj)), valid)
                clip = dict(obj, start=10, end=25)
                if valid:
                    layered.validate(clip, {})
                    self.assertEqual(validate_gradients([clip], 10), {f for pair in intervals for f in pair})
                else:
                    with self.assertRaises(ValueError):
                        validate_gradients([clip], 10)

    def test_exact_runs_do_not_bridge_gaps_changes_or_returns(self):
        def holds(a, b, context=""):
            return dict(frame=a, end_frame=b, fact="holds a cup", context=context)

        release = dict(frame=10, end_frame=10, fact="sets cup down", context="")
        evidence = [holds(1, 2), holds(3, 3), holds(4, 6), holds(8, 9), release,
                    holds(11, 11), holds(12, 13, "door opens")]
        original = deepcopy(evidence)
        self.assertEqual(layered.compact_evidence(evidence), [holds(1, 6), *original[3:]])
        self.assertEqual(evidence, original)

    def test_vlm_selects_arbitrary_observations_including_a_single_interior_frame(self):
        req = dict(schema="gradient", memory=dict(scenes={}), start=192, end=255, layered=True)
        for frames, valid in [([214], True), ([192, 255], True), ([193, 199, 237], True),
                              ([], False), ([213, 213], False), ([213, 199], False),
                              ([191], False), ([256], False)]:
            obj = request(dict.fromkeys(layered.LEVELS, "GAP"), "NOT_COVERED")
            obj["evidence"] = [dict(frame=f, end_frame=f, fact="person", context="desk") for f in frames]
            self.assertEqual(Prefix(req).accept(json.dumps(obj)), valid, frames)

    def test_short_cue_across_batch_and_scene_cut(self):
        a = dict(description="wall", events=[], entities={})
        initial = dict(global_summary="walk", scenes={"A": a})
        cue = dict(frame=63, start_s=63.1, end_s=63.14, text="word")
        record = dict(start_frame=63, end_frame=63, visual="wall", cues=[cue])
        m = scene_timeline.attach(
            dict(scenes={}),
            initial,
            [record],
            [dict(frame=63, scene="A")],
            embed_subtitles=True,
        )
        before = deepcopy(m["scenes"]["A"])
        sem = dict(
            global_summary="walk", scenes={"A": a, "B": dict(a, description="street")}
        )
        record = dict(start_frame=64, end_frame=64, visual="street", cues=[])
        final = scene_timeline.attach(
            m, sem, [record], [dict(frame=64, scene="B")], embed_subtitles=True
        )
        self.assertEqual(
            model_memory(final)["scenes"]["A"]["timeline"][0]["subtitles"][0]["nearby_frames"], [63, 64]
        )
        self.assertNotIn("subtitles", final["scenes"]["B"]["timeline"][0])
        self.assertEqual(before, final["scenes"]["A"])
        self.assertNotIn("nearby_frames", json.dumps(final))
        self.assertIn(
            scene_timeline.EMBEDDED_QA,
            question_prompt(final, "question", ["a", "b", "c"], 1),
        )

    def test_changing_external_subtitles_cannot_change_either_generation_request(self):
        class Model(FakeVLM):
            prompt_version = layered.VERSION

            def evaluate_clips(self, group, memory):
                self.visual.append(deepcopy((group, memory)))
                obs = request(dict.fromkeys(layered.LEVELS, "GAP"), "NOT_COVERED")
                entry = obs["evidence"][0]
                entry.update(frame=3, end_frame=4)
                obs["evidence"].extend([dict(entry, frame=5, end_frame=6),
                                        dict(entry, frame=8, end_frame=8)])
                return [obs], times(1)

            def ask(self, instruction, data, *, template, validate, evidence_frames):
                self.edits.append(deepcopy((instruction, data, template, evidence_frames)))
                self.last_timing = times(1)
                event = dict(id="e0", start_frame=3, end_frame=6, event="bag opens", phases={})
                obs = dict(frame=3, relation="state", reference="open")
                return validate(dict(
                    reason="new bag", layers=dict.fromkeys(layered.LEVELS, "GAP"),
                    coverage="NOT_COVERED", global_summary="A person opens a bag",
                    scenes={"room": dict(events=[event], entities={"bag": dict(observations=[obs])})},
                    scene_spans=[dict(frame=0, scene="room")]))

        requests = []
        for frame, text in [(1, "first quote"), (5, "middle"), (8, "second quote"), (None, None)]:
            m, model = Memory(), Model()
            m.data.pop("change_log")
            index = None if frame is None else {frame: [dict(start_s=frame, end_s=frame+.2, text=text)]}
            group = [(0, [SimpleNamespace(info={}) for _ in range(10)], 0.0)]
            pending = evaluate_group(model, m, group, subtitle_index=index)
            commit_group(model, m, pending)
            self.assertEqual(model.edits[0][-1], {3, 6, 8})
            sent = model.edits[0][1]["vlgrads"][0]["evidence"]
            self.assertEqual(sent[0]["end_frame"], 6)
            self.assertEqual(sent[1], pending["clips"][0]["evidence"][2])
            self.assertEqual(len(pending["clips"][0]["evidence"]), 3)
            requests.append((model.visual, model.edits, semantic_memory(m.data)))
            scene = m.data["scenes"]["room"]
            if frame is None:
                self.assertNotIn("subtitles", scene)
            else:
                self.assertEqual(scene["subtitles"], [dict(index[frame][0], frame=frame)])
        for other in requests[1:]:
            self.assertEqual(requests[0], other)

    def test_no_placeholder_or_uncertain_first_scene(self):
        first = request(judgments(scene="GAP"), "NOT_COVERED")
        with self.assertRaisesRegex(ValueError, "placeholder"):
            layered.validate(dict(first, feedback="dated comparison"), {})
        with self.assertRaisesRegex(ValueError, "first scene"):
            layered.validate(dict(first, layers=judgments(scene="UNCERTAIN")), {})

    def test_evidence_before_classification(self):
        req = dict(
            schema="gradient",
            memory=dict(scenes={"room": dict(events=[])}),
            start=0,
            end=0,
            layered=True,
        )
        for levels, label, allowed in [
            (judgments(), "FULLY_COVERED", True),
            (judgments(event="GAP"), "FULLY_COVERED", False),
            (judgments(state="GAP"), "PARTIALLY_COVERED", True),
            (judgments(entity="UNCERTAIN"), "CONFLICT", True),
            (judgments(scene="ABSENT", event="GAP"), "CONFLICT", False),
        ]:
            obj = request(levels, label)
            self.assertEqual(Prefix(req).accept(json.dumps(obj)), allowed)
        obj = request(judgments(), "FULLY_COVERED")
        del obj["evidence"][0]["context"]
        self.assertFalse(Prefix(req).accept(json.dumps(obj)))
        self.assertFalse(Prefix(req).accept('{"coverage":'))

    def test_gap_cannot_disappear_from_batch(self):
        grads = [request(judgments(entity="GAP"), "PARTIALLY_COVERED")]
        history = {"room": dict(events=[], entities={})}
        obj = dict(
            reason="new bag",
            layers=judgments(),
            coverage="FULLY_COVERED",
            global_summary="",
            scenes={},
            scene_spans=[dict(frame=0, scene="room")],
        )
        req = dict(
            schema="decision",
            memory=dict(scenes=history),
            start=0,
            end=0,
            evidence_frames={0},
            scene_timeline=True,
            layered=True,
            vlgrads=grads,
        )
        self.assertFalse(Prefix(req).accept(json.dumps(obj)))
        with self.assertRaisesRegex(ValueError, "basis"):
            layered.validate_writes(obj, obj, history, grads)
        obj.update(
            coverage="CONFLICT",
            layers=reviews(entity="UNCERTAIN"),
            reason="occlusion prevents identification",
        )
        self.assertTrue(Prefix(req).accept(json.dumps(obj)))
        self.assertEqual(
            layered.validate_writes(obj, obj, history, grads)["coverage"], "CONFLICT"
        )
        obj.update(
            coverage="FULLY_COVERED",
            layers=reviews(),
            reason="Same bag beside the desk",
        )
        self.assertTrue(Prefix(req).accept(json.dumps(obj)))
        edit = layered.validate_writes(obj, obj, history, grads)
        self.assertEqual(edit["layers"]["entity"], "COVERED")
        self.assertTrue(edit["layer_basis"]["entity"])

    def test_gaps_require_corresponding_edits(self):
        for key in layered.LEVELS:
            obj = dict(layers=reviews(**{key: "GAP"}), coverage="PARTIALLY_COVERED")
            with self.assertRaises(ValueError):
                layered.validate_writes(dict(scenes={}), obj, {"room": {}}, [])
        obj = dict(layers=reviews(state="GAP"), coverage="PARTIALLY_COVERED")
        with self.assertRaisesRegex(ValueError, "entity"):
            layered.validate_writes(
                dict(scenes={"room": dict(entities={}, events=[{}])}),
                obj,
                {"room": {}},
                [],
            )

    def test_resume_rejects_unreviewed_layer_decisions(self):
        first = dict(coverage="NOT_COVERED", layers=judgments(scene="GAP"))
        second = dict(coverage="PARTIALLY_COVERED", layers=judgments(event="GAP"))
        with self.assertRaises(ValueError):
            layered.check_saved_batches([first, second])
        second["layer_basis"] = dict.fromkeys(layered.LEVELS, "comparison with prior observations")
        layered.check_saved_batches([first, second])

    def test_one_copy_of_each_subtitle_with_scene_revisit_and_merge(self):
        def item(i):
            cue = dict(frame=i, start_s=i, end_s=i + 0.1, text="word" + str(i))
            return dict(start_frame=i, end_frame=i, visual="table", cues=[cue])

        base = dict(
            global_summary="A tour",
            scenes={n: dict(description=n, events=[], entities={}) for n in "AB"},
        )
        spans = [dict(frame=i, scene=s) for i, s in enumerate("ABA")]
        first = scene_timeline.attach(
            dict(scenes={}),
            base,
            [item(i) for i in range(3)],
            spans,
            embed_subtitles=True,
        )
        before = deepcopy(first)
        second = scene_timeline.attach(
            first,
            semantic_memory(first),
            [item(3)],
            [dict(frame=3, scene="A")],
            embed_subtitles=True,
        )
        self.assertEqual(before, first)
        self.assertEqual(base, semantic_memory(second))
        scene = second["scenes"]["A"]
        self.assertNotIn("subtitles", scene)
        self.assertNotIn("subtitle_ids", json.dumps(second))
        self.assertEqual([c["text"] for c in scene["timeline"][1]["subtitles"]], ["word2", "word3"])
        self.assertEqual(scene["timeline"][1]["subtitles"][1]["frame"], 3)
        prompt = question_prompt(second, "which", ["one", "two", "three"], 1)
        for i in range(4):
            self.assertEqual(prompt.count("word" + str(i)), 1)
        self.assertNotIn("subtitle_ids", prompt)
        report = dict(
            memory_layout=layered.TIMELINE_LAYOUT,
            prompt_version="v5",
            memory=second,
            clips=[dict(evidence=[dict(frame=i, fact="table") for i in range(4)])],
            batches=[dict(start=0, end=3, subtitle_count=4, scene_spans=spans)],
        )
        scene_timeline.audit(report)
        scene["timeline"][1]["subtitle_ids"] = [1, 1]
        with self.assertRaisesRegex(ValueError, "subtitle link"):
            scene_timeline.audit(report)

    def test_dated_entity_write_and_context_survive_commit(self):
        class Model(FakeVLM):
            prompt_version = layered.VERSION

            def evaluate_clips(self, group, memory):
                self.visual.append(memory)
                row = request(judgments(state="GAP"), "PARTIALLY_COVERED")
                row["evidence"][0].update(frame=1, end_frame=1)
                return [row], times(1)

            def ask(self, instruction, data, *, template, validate, evidence_frames):
                self.edits.append(data)
                self.last_timing = times(1)
                obs = dict(frame=1, aspect="state", relation="state", reference="open")
                return validate(
                    dict(
                        reason="bag opens",
                        layers=reviews(state="GAP"),
                        coverage="PARTIALLY_COVERED",
                        global_summary="",
                        scenes={
                            "room": dict(entities={"bag": dict(observations=[obs])})
                        },
                        scene_spans=[dict(frame=1, scene="room")],
                    )
                )

        m = Memory()
        m.data = dict(
            global_summary="room",
            scenes={"room": dict(description="", events=[], entities={},
                subtitles=[dict(frame=0, start_s=0, end_s=0.5, text="earlier dialogue")],
                time_ranges=[dict(start_frame=0, end_frame=0)])},
        )
        m.last_frame = 0
        old = deepcopy(m.data)
        model = Model()
        img = SimpleNamespace(
            info=dict(subtitle_cues=[dict(text="click", start_s=1, end_s=1.2)])
        )
        pending = evaluate_group(model, m, [(1, [img], 0.0)])
        row = commit_group(model, m, pending)
        self.assertEqual(row["layers"]["state"], "GAP")
        self.assertEqual(row["outcome"], "committed")
        scene = m.data["scenes"]["room"]
        self.assertEqual(scene["subtitles"][:1], old["scenes"]["room"]["subtitles"])
        self.assertNotIn("earlier dialogue", json.dumps(model.edits))
        self.assertNotIn("earlier dialogue", json.dumps(model.visual))
        self.assertNotIn("timeline", scene)
        self.assertNotIn("timeline_observations", row)
        self.assertIn("shelf", pending["clips"][0]["evidence"][0]["context"])
        self.assertEqual(scene["entities"]["bag"]["observations"][0]["reference"], "open")
        self.assertEqual(scene["subtitles"][1]["text"], "click")
        self.assertNotIn("click", json.dumps(model.edits))
        self.assertNotIn("subtitles", model.edits[0]["vlgrads"][0]["evidence"][0])
