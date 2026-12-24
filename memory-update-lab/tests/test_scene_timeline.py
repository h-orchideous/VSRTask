"""V4 tests exercise actual commit, projection, replay checks and constrained decoding."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from evaluation.longvideobench import question_prompt
from inference.constrained_output import Prefix
from memory.batch_memory import evaluate_group, commit_group
from memory.memory_pipeline import Memory, semantic_memory
from memory import scene_timeline as st
from tests.test_batch_memory import FakeVLM, times


def sample(frame, text):
    return dict(frame=frame, start_s=frame + .05, end_s=frame + .2, text=text)


class TimelineVLM(FakeVLM):
    prompt_version = st.VERSION

    def evaluate_clips(self, group, memory):
        self.visual.append(deepcopy(memory))
        return [dict(coverage="FULLY_COVERED", feedback="unchanged",
                     evidence=[dict(frame=64, fact="Red cup"), dict(frame=65, fact="Red cup")])], times(1)

    def ask(self, instruction, data, *, template, validate, evidence_frames):
        self.edits.append(data)
        self.last_timing = times(1)
        return validate(dict(coverage="FULLY_COVERED", reason="same room", global_summary="",
                             scenes={}, scene_spans=[dict(frame=64, scene="room")]))


class TimelineTest(unittest.TestCase):
    def test_missing_scene_brace_on_retry_preserves_evidence_and_constrains_spans(self):
        req = dict(memory=dict(scenes={}), start=0, end=1, scene_timeline=True, allow_span_repair=True)
        scene = dict(description="room", events=[
            dict(id="e0", start_frame=0, end_frame=1, event="walk", phases={})], entities={})
        expected = dict(coverage="NOT_COVERED", reason="new", global_summary="walking",
                        scenes={"room": scene}, scene_spans=[dict(frame=0, scene="room")])
        draft = json.dumps(expected).replace('}, "scene_spans":', ', "scene_spans":')
        parser = Prefix(req)
        self.assertFalse(parser.accept(draft.replace('"scene": "room"', '"scene": "other"')))
        self.assertTrue(parser.accept(draft))
        self.assertEqual(parser.mode, "done")
        self.assertTrue(parser.closed_scenes)
        self.assertEqual(parser.decoded_json(draft), expected)

    def test_malformed_optimizer_stops_before_generation_limit(self):
        req = dict(memory=dict(scenes={}), start=0, end=1, scene_timeline=True)
        parser = Prefix(req)
        self.assertTrue(parser.accept('{"coverage":"NOT_COVERED","reason":"a","global_summary":"b",'
                                      '"scenes":{"scene_spans":'))
        self.assertEqual(parser.mode, "misplaced_spans")
        parser = Prefix(req)
        self.assertTrue(parser.accept('{"coverage":"NOT_COVERED","reason":"unfinished' + " }" * 10))
        self.assertEqual(parser.mode, "brace_loop")

    def test_redundant_scene_starts_do_not_fragment_time_ranges(self):
        history = dict(global_summary="home", scenes={"A":dict(events=[], entities={})})
        obj = dict(coverage="FULLY_COVERED",reason="same",global_summary="",scenes={},
                   scene_spans=[dict(frame=f,scene="A") for f in (0,12,32)])
        edit = st.validate_edit(obj, 0, 32, history, {0,12,32})
        self.assertEqual(edit["scene_spans"], [dict(frame=0,scene="A")])
        records = [dict(start_frame=f,end_frame=f,visual="cup",cues=[]) for f in (0,12,32)]
        scene = st.attach(history, history, records, edit["scene_spans"])["scenes"]["A"]
        self.assertEqual(scene["time_ranges"], [dict(start_frame=0,end_frame=32)])
        self.assertEqual(len(scene["timeline"]), 3)

    def test_covered_revisit_records_cues_without_rewriting_history(self):
        m, model = Memory(), TimelineVLM()
        m.last_frame = 63
        m.data = dict(global_summary="home", scenes={"room":dict(
            description="A room", entities={}, events=[], time_ranges=[dict(start_frame=0, end_frame=63)],
            timeline=[dict(start_frame=63, end_frame=63, visual="Red cup", event_ids=[], entity_ids=[],
                           cues=[sample(63, "old")])])})
        old = deepcopy(m.data)
        images = [SimpleNamespace(info=dict(subtitle_cues=[dict(start_s=i+.05, end_s=i+.2, text=word)]))
                  for i, word in [(64, "[Applause]"), (65, "hello")]]
        pending = evaluate_group(model, m, [(64, images, 0.)])
        self.assertEqual(m.data, old)
        batch = commit_group(model, m, json.loads(json.dumps(pending)))
        self.assertEqual(batch["outcome"], "skipped")
        self.assertEqual(batch["subtitle_count"], 2)
        self.assertEqual(model.visual[0], semantic_memory(old))
        self.assertNotIn("timeline", model.edits[0]["memory"]["scenes"]["room"])
        self.assertEqual(semantic_memory(m.data), semantic_memory(old))
        scene = m.data["scenes"]["room"]
        self.assertEqual(scene["time_ranges"], [dict(start_frame=0, end_frame=65)])
        self.assertEqual(len(scene["timeline"]), 1)
        self.assertEqual([c["text"] for c in scene["timeline"][0]["cues"]], ["old", "[Applause]", "hello"])
        self.assertNotIn("change_log", m.data)
        prompt = question_prompt(m.data, "Which cup?", ["blue", "red", "green"], 1)
        self.assertIn(st.QA, prompt)
        self.assertIn("[Applause]", prompt)
        self.assertIn("Red cup", prompt)

    def test_anchors_allow_extra_changes_but_no_missing_evidence(self):
        req = dict(schema="gradient", memory=dict(scenes={}), start=0, end=6, anchors=[0,3,6])
        for frames, valid in [([0,2,3,6], True), ([0,6], False), ([1,3,6], False),
                              ([0,3], False), ([0,3,3,6], False), ([0,3,6,6], False)]:
            row = dict(coverage="NOT_COVERED", feedback="new",
                       evidence=[dict(frame=i, fact="room") for i in frames])
            self.assertEqual(Prefix(req).accept(json.dumps(row)), valid)
        rows = [dict(start=0, end=6, evidence=[dict(frame=i, fact="room") for i in [0,6]])]
        with self.assertRaisesRegex(ValueError, "Missing visual"):
            st.batch_timeline(rows, [dict(cues=[sample(3,"hi")])])

    def test_editor_grammar_requires_model_scene_mapping_even_on_skip(self):
        prior = dict(scenes={k:dict(events=[]) for k in ("room","park")})
        req = dict(memory=prior, start=64, end=73, evidence_frames={64,70,73}, scene_timeline=True)
        for spans, valid in [([(64, "room"),(70, "park")], True), ([], False),
                             ([(64, "hall")], False), ([(70, "room")], False),
                             ([(64,"room"),(69,"park")],False)]:
            edit = dict(coverage="FULLY_COVERED", reason="same", global_summary="", scenes={},
                        scene_spans=[dict(frame=i,scene=s) for i,s in spans])
            self.assertEqual(Prefix(req).accept(json.dumps(edit)), valid)
        self.assertNotIn("change_log", st.FORMAT + st.EDITOR)

    def test_return_and_links_after_compression(self):
        a = dict(description="A", events=[dict(id="0:0",start_frame=0,end_frame=2)],
                 entities={"cup":dict(observations=[dict(frame=0)])})
        b = dict(description="B", events=[], entities={})
        initial = dict(global_summary="walk", scenes={"A":a,"B":b})
        spans = [dict(frame=i,scene=s) for i,s in enumerate("ABA")]
        records = [dict(start_frame=i,end_frame=i,visual="cup",cues=[sample(i,"hi")]) for i in range(3)]
        memory = st.attach(dict(scenes={}), initial, records, spans)
        room = memory["scenes"]["A"]
        self.assertEqual(len(room["time_ranges"]), 2)
        self.assertEqual(room["timeline"][0]["entity_ids"], ["cup"])
        self.assertEqual(room["timeline"][0]["event_ids"], ["0:0"])
        self.assertEqual(room["timeline"][1]["entity_ids"], [])
        report = dict(memory_layout=st.TIMELINE_LAYOUT, memory=memory,
                      clips=[dict(evidence=[dict(frame=i,fact="cup") for i in range(3)])],
                      batches=[dict(start=0,end=2,subtitle_count=3,scene_spans=spans)])
        st.audit(report)
        compact = st.attach(memory, dict(global_summary="walk", scenes={"A":b,"B":b}), [], [])
        first = compact["scenes"]["A"]["timeline"][0]
        self.assertEqual(first["entity_ids"], [])
        self.assertEqual(first["event_ids"], [])
        self.assertEqual(first["cues"], [sample(0,"hi")])
        room["timeline"][0]["cues"] = []
        with self.assertRaisesRegex(ValueError, "lost subtitles"):
            st.audit(report)
