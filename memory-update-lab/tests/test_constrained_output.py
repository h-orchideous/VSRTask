"""Constrained generation must accept the actual template and leave content to the model."""
import json
import unittest
from inference.constrained_output import Prefix, repeated_sentence_suffix
from memory.memory_feedback import DECISION_FORMAT
from memory.memory_pipeline import empty_memory, empty_scene, checked_clip_decision
from evaluation.summarize_vsr import stage_times, timing_summary


class OutputTest(unittest.TestCase):
    def setUp(self):
        self.data = dict(start=64, end=75, memory=empty_memory())
        self.reply = DECISION_FORMAT.split("\nReplace")[0].replace("INTEGER", "68").replace("LABEL", "NOT_COVERED")

    def test_token_boundaries(self):
        for step in (1, 3, 8, len(self.reply)):
            p = Prefix(self.data)
            for i in range(0, len(self.reply), step):
                self.assertTrue(p.accept(self.reply[i:i+step]))
            self.assertEqual(p.mode, "done")
            self.assertFalse(p.accept("}"))
        checked_clip_decision(json.loads(self.reply), 64, 75, self.data["memory"])

    def test_visual_prose_loop_ends_only_the_string(self):
        p = Prefix(dict(self.data, schema="gradient"))
        self.assertTrue(p.accept('{"coverage":"NOT_COVERED","feedback":"'))
        cycle = "The room contains a wooden chair and two beds. A lamp stands near the door."
        self.assertTrue(p.accept(cycle + " " + cycle[:-1]))
        self.assertFalse(p.accept(". The"))
        self.assertEqual(p.repeat_stops, 0)
        self.assertTrue(p.accept('.","evidence":[{"frame":64,"fact":"Chair near bed."}]}'))
        self.assertEqual((p.mode, p.repeat_stops), ("done", 1))

    def test_distinct_frames_and_nonrepeated_prose_are_allowed(self):
        sentence = "The white chair stands beside the wooden table."
        self.assertFalse(repeated_sentence_suffix(sentence + " " + sentence.replace("white", "green")))
        self.assertFalse(repeated_sentence_suffix("Door. Door."))
        self.assertFalse(repeated_sentence_suffix("this long open phrase without a terminator " * 3))
        row = dict(coverage="NOT_COVERED", feedback=sentence,
                   evidence=[dict(frame=i, fact=sentence) for i in (65, 71)])
        p = Prefix(dict(self.data, schema="gradient"))
        self.assertTrue(p.accept(json.dumps(row)))
        self.assertEqual(p.repeat_stops, 0)

    def test_loop_aborts_draft_even_when_new_handles_differ(self):
        def parse(dates):
            edit = json.loads(self.reply)
            scene = edit["scenes"]["scene name"]
            scene["entities"] = {}
            scene["events"] = [dict(id=f"e{i}", start_frame=f, end_frame=f,
                                    event="Same action", phases={}) for i, f in enumerate(dates)]
            p = Prefix(self.data)
            self.assertTrue(p.accept(json.dumps(edit)))
            return p.mode
        self.assertEqual(parse([64, 65, 66, 67]), "done")
        self.assertEqual(parse([64, 65, 66, 64, 65, 66]), "event_loop")
        self.assertEqual(parse([68, 68, 68]), "event_loop")
        self.assertEqual(parse([64, 65, 68, 70]), "done")

    def test_invalid_candidates_are_atomic(self):
        for invalid in (self.reply.replace("68", "63", 1), self.reply.replace('"end_frame":68', '"end_frame":65'),
                        self.reply.replace('"event_id":"e0"', '"event_id":"e1"'),
                        self.reply.replace('"frame":68,"event_id"', '"frame":69,"event_id"'),
                        self.reply.replace('"reference":"landmark"', '"reference":""'),
                        self.reply.replace('}}}}}', '}}}}]}'), self.reply.replace('"id":"e0"', '"id":""')):
            p = Prefix(self.data)
            self.assertFalse(p.accept(invalid), invalid)
            self.assertTrue(p.accept(self.reply))

    def test_summary_cannot_be_written_as_a_scene(self):
        for field in ("change_log", "global_summary"):
            self.assertFalse(Prefix(self.data).accept(self.reply.replace("scene name", field)))
        self.assertEqual(list(json.loads(self.reply))[-1], "scenes")

    def test_update_cannot_end_on_only_an_unchanged_scene(self):
        old = dict(empty_scene(), description="A courtyard.")
        self.data["memory"]["scenes"]["yard"] = old
        for coverage in ("NOT_COVERED", "PARTIALLY_COVERED"):
            echo = dict(coverage=coverage, reason="New view.", global_summary="", change_log=[],
                        scenes={"yard": dict(old, description=" A courtyard. ")})
            text = json.dumps(echo)
            p = Prefix(self.data)
            self.assertFalse(p.accept(text))
            self.assertTrue(p.accept(text[:-2]))
            self.assertFalse(p.accept("}}"))
            # A following scene can supply the update, without fabricating
            # a new entity in the previous scene.
            new = json.loads(self.reply)["scenes"]
            suffix = ", " + json.dumps(new)[1:] + "}"
            self.assertTrue(p.accept(suffix))
            delta = checked_clip_decision(json.loads(text[:-2]+suffix), 64, 75, self.data["memory"])
            self.assertEqual(delta["scenes"].keys(), new.keys())
            echo["scenes"]["yard"]["description"] = "A courtyard with two gates."
            self.assertTrue(Prefix(self.data).accept(json.dumps(echo)))

    def test_history_revision_and_link_ownership(self):
        self.data["memory"]["scenes"]["room"] = dict(empty_scene(), events=[dict(id="0:0")])
        patch = self.reply.replace('"e0"', '"0:0"')
        self.assertFalse(Prefix(self.data).accept(patch))
        self.assertTrue(Prefix(self.data).accept(patch.replace("scene name", "room")))
        skip = dict(coverage="FULLY_COVERED",reason="Identical.",global_summary="",change_log=[],scenes={})
        self.assertTrue(Prefix(self.data).accept(json.dumps(skip)))
        self.assertFalse(Prefix(self.data).accept(json.dumps(dict(skip, scenes={"room":{}}))))

    def test_independent_observation_in_last_short_clip(self):
        self.data["end"] = 64
        scene = empty_scene()
        obs = dict(frame=64,aspect="state",relation="state",reference='a "red" cup')
        scene["entities"]["cup"] = dict(description="", instance_id="cup1", observations=[obs])
        edit = dict(coverage="NOT_COVERED",reason="New.",global_summary="A cup.",change_log=[],scenes={"room":scene})
        p = Prefix(self.data)
        self.assertTrue(p.accept(json.dumps(edit)))
        self.assertEqual(p.mode, "done")
        self.assertFalse(Prefix(self.data).accept(json.dumps(edit).replace("64", "65")))
        scene["entities"]["cup"]["observations"] = []
        self.assertFalse(Prefix(self.data).accept(json.dumps(edit)))

    def test_local_event_handles_and_existing_revisions(self):
        self.data["memory"]["scenes"]["room"] = dict(empty_scene(), events=[dict(id="0:2")])
        self.data["memory"]["scenes"]["hall"] = dict(empty_scene(), events=[dict(id="0:5")])
        edit = json.loads(self.reply.replace("scene name", "room"))
        events = edit["scenes"]["room"]["events"]
        events.append(dict(events[0], id="0:2", event="Updated event"))
        events.extend(dict(events[0], id=f"e{i}", event=f"Action {i}") for i in range(1, 15))
        self.assertTrue(Prefix(self.data).accept(json.dumps(edit)))
        for invalid in ("0:5", "0:6", "0:2", "e0"):
            events[-1]["id"] = invalid
            self.assertFalse(Prefix(self.data).accept(json.dumps(edit)))

    def test_exclude_repairs_and_incomplete_measurements(self):
        times = dict(prepare_s=2, generate_decode_s=3, setup_s=1, retry_s=10)
        clip = dict(times, decode_s=4, validation_s=20, memory_s=1)
        qa = dict(clips=[clip, clip], qa_timing=times)
        row = stage_times(qa)
        self.assertEqual((row["read_s"], row["update_s"], row["qa_s"], row["total_s"]), (8, 14, 6, 28))
        self.assertEqual(row["retry_s"], 30)
        self.assertEqual(row["validation_s"], 40)
        self.assertEqual(timing_summary([{}, {"timing": row}])["measured"], 1)
        clip["recovered_after_validation"] = True
        self.assertIsNone(stage_times(qa))
        del clip["recovered_after_validation"], clip["setup_s"]
        self.assertIsNone(stage_times(qa))
