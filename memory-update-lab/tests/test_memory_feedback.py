"""Test entity and event edits through the current batch commit path."""
import json
import unittest
from copy import deepcopy

from memory.batch_memory import commit_group
from inference.inference_options import InferenceOptions
from memory.memory_feedback import DECISION_FORMAT
from memory.memory_pipeline import Memory


class SingleCallModel:
    options = InferenceOptions(memory_token_budget=0)
    last_timing = {}

    def __init__(self, response):
        self.response = response
        self.calls = []

    def ask(self, instruction, data, *, template, validate, evidence_frames):
        if self.calls:
            raise AssertionError("One update per batch")
        self.calls.append((instruction, deepcopy(data)))
        return validate(deepcopy(self.response))


def apply_edit(model, memory, start, images):
    clip = dict(start=start, end=start+len(images)-1, coverage="NOT_COVERED",
                feedback="New evidence.", evidence=[dict(frame=start, fact="Visible scene.")])
    return commit_group(model, memory, dict(clips=[clip], evaluator={}))


def nested_clip():
    # Deliberately out of order. Local IDs are unrelated to permanent IDs.
    return {
        "coverage": "NOT_COVERED", "reason": "The camera enters a hallway.",
        "global_summary": "The camera starts in a bathroom. A hallway comes into view.",
        "scenes": {
            "hallway": dict(description="A door.", events=[
                dict(id="h", start_frame=10, end_frame=63, event="The camera pans.")],
                entities={"rug": dict(entity="rug", observations=[
                    dict(event_id="h", frame=12, aspect="location", relation="on", reference="floor")])}),
            "bathroom": dict(description="A sink.", events=[
                dict(id="b", start_frame=0, end_frame=9, event="The camera turns.")], entities={})},
        "change_log": [],
    }


class StructuredDecisionTests(unittest.TestCase):
    def setUp(self):
        self.memory = Memory()
        self.images = [object() for _ in range(64)]

    def test_whole_memory_revision_retains_prior_evidence_without_new_event(self):
        self.memory.update(nested_clip(), 0, 63)
        prior = deepcopy(self.memory.data)
        overview = "A tour starts in the bathroom and follows the hallway to the stairs."
        edit = dict(coverage="PARTIALLY_COVERED", reason="The hallway tour continues.", global_summary=overview,
                    scenes={"hallway": dict(description="", events=[
                        dict(id="0:1", start_frame=64, end_frame=80,
                             event="The pan continues down the hallway to the stairs.")],
                        entities={"rug": dict(entity="rug", observations=[
                            dict(frame=72, event_id="0:1", relation="on", reference="stairs")])})})
        model = SingleCallModel(edit)
        log = apply_edit(model, self.memory, 64, self.images)
        data = self.memory.data
        self.assertEqual(model.calls[0][1]["memory"], prior)
        self.assertEqual(data["global_summary"], overview)
        self.assertTrue(log["overview_updated"])
        self.assertEqual((log["added_event_ids"], log["revised_event_ids"]), ([], ["0:1"]))
        self.assertEqual(data["scenes"]["bathroom"], prior["scenes"]["bathroom"])
        event, = data["scenes"]["hallway"]["events"]
        self.assertEqual((event["start_frame"], event["end_frame"]), (10, 80))
        self.assertIn("stairs", event["event"])
        self.assertEqual([(x["frame"], x["event_id"]) for x in data["scenes"]["hallway"]["entities"]["rug"]["observations"]],
                         [(12, "0:1"), (72, "0:1")])
        self.assertEqual(data["change_log"], [])
        same = SingleCallModel(dict(coverage="FULLY_COVERED", reason="Still the same view."))
        self.assertEqual(apply_edit(same, self.memory, 128, self.images)["outcome"], "skipped")
        self.assertEqual(same.calls[0][1]["memory"], data)
        self.assertEqual(self.memory.data, data)

    def test_stable_phase_and_entity_description_across_revisions(self):
        initial = nested_clip()
        event = initial["scenes"]["hallway"]["events"][0]
        event["phases"] = {"entry": dict(start_frame=10, end_frame=12, summary="A door opens."),
                           "walk": dict(start_frame=13, end_frame=63, summary="A person walks.")}
        initial["scenes"]["hallway"]["entities"]["rug"]["description"] = "A red woven rug."
        apply_edit(SingleCallModel(initial), self.memory, 0, self.images)
        edit = dict(coverage="PARTIALLY_COVERED", reason="The walk continues.", global_summary="",
                    scenes={"hallway": dict(description="", events=[
                        dict(id="0:1", start_frame=64, end_frame=80, event="Walk down the hall.",
                             phases={"walk": dict(start_frame=64, end_frame=72, summary="Walk to the stairs."),
                                     "stop": dict(start_frame=73, end_frame=80, summary="Stop.")})],
                        entities={"rug": dict(entity="rug", description="", observations=[
                            dict(frame=72, event_id="0:1", relation="on", reference="stairs")])})})
        apply_edit(SingleCallModel(edit), self.memory, 64, self.images)
        event, = self.memory.data["scenes"]["hallway"]["events"]
        self.assertEqual(list(event["phases"]), ["entry", "walk", "stop"])
        self.assertEqual(event["phases"]["walk"], dict(start_frame=13, end_frame=72, summary="Walk to the stairs."))
        self.assertEqual(self.memory.data["scenes"]["hallway"]["entities"]["rug"]["description"], "A red woven rug.")
        self.assertEqual(self.memory.data["global_summary"], "The camera starts in a bathroom. A hallway comes into view.")

    def test_invalid_phase_or_ungrounded_description_is_rejected(self):
        raw = nested_clip()
        raw["scenes"]["hallway"]["events"][0]["phases"] = {
            "enter": dict(start_frame=9, end_frame=20, summary="Enter the hall.")}
        with self.assertRaisesRegex(ValueError, "Frame range"):
            apply_edit(SingleCallModel(raw), self.memory, 0, self.images)
        raw = nested_clip()
        raw["scenes"]["hallway"]["entities"]["rug"].update(description="A red rug.", observations=[])
        with self.assertRaisesRegex(ValueError, "dated observation"):
            apply_edit(SingleCallModel(raw), self.memory, 0, self.images)
        self.assertEqual(self.memory.data, Memory().data)

    def test_full_revision_can_include_unchanged_history_and_original_event_start(self):
        raw = nested_clip()
        raw["scenes"]["hallway"]["events"][0]["phases"] = {
            "entry": dict(start_frame=10, end_frame=22, summary="The camera enters the hallway.")}
        self.memory.update(raw, 0, 63)
        revision = deepcopy(self.memory.data)
        revision.update(coverage="PARTIALLY_COVERED", reason="A doorway comes into view.")
        event = revision["scenes"]["hallway"]["events"][0]
        event.update(end_frame=90, event="The tour continues down the hallway to a doorway.")
        event["phases"]["door"] = dict(start_frame=70, end_frame=88, summary="A doorway comes into view.")
        obs = revision["scenes"]["hallway"]["entities"]["rug"]["observations"]
        obs.append(dict(obs[0], frame=70, reference="doorway"))
        invalid = deepcopy(revision)
        invalid["scenes"]["hallway"]["entities"]["rug"]["observations"][0]["reference"] = "invented"
        with self.assertRaisesRegex(ValueError, "Observation frame"):
            self.memory.update(invalid, 64, 127)
        log = apply_edit(SingleCallModel(revision), self.memory, 64, self.images)
        self.assertEqual(log["revised_event_ids"], ["0:1"])
        self.assertEqual(log["added_event_ids"], [])
        self.assertEqual(self.memory.data["scenes"]["hallway"]["events"], [event])
        self.assertEqual(self.memory.data["scenes"]["hallway"]["entities"]["rug"]["observations"], obs)

    def test_replayed_record_must_be_exact_to_be_idempotent(self):
        self.memory.update(nested_clip(), 0, 63)
        old = deepcopy(self.memory.data["scenes"]["bathroom"])
        edit = dict(coverage="PARTIALLY_COVERED", reason="A new phase.", global_summary="A longer tour.",
                    scenes={"bathroom": deepcopy(old)})
        edit["scenes"]["bathroom"]["description"] += " Extra detail."
        self.assertEqual(self.memory.update(edit, 64, 127), [])
        self.assertEqual(self.memory.data["scenes"]["bathroom"]["events"], old["events"])
        self.assertEqual(self.memory.data["scenes"]["bathroom"]["description"], old["description"] + " Extra detail.")
        self.assertEqual(self.memory.update(edit, 128, 191), [])
        self.assertEqual(self.memory.data["scenes"]["bathroom"]["events"], old["events"])

    def test_skip_label_wins_over_summary_and_is_logged(self):
        self.memory.update(nested_clip(), 0, 63)
        before = deepcopy(self.memory.data)
        reply = dict(coverage="FULLY_COVERED", reason="Same tour.", global_summary="Alternative summary.")
        log = apply_edit(SingleCallModel(reply), self.memory, 64, self.images)
        self.assertTrue(log["summary_ignored_on_skip"])
        self.assertEqual(log["outcome"], "skipped")
        self.assertEqual(self.memory.data, before)

    def test_cross_scene_revision_is_atomic(self):
        self.memory.update(nested_clip(), 0, 63)
        before = deepcopy(self.memory.data)
        for ref in ("0:0",):
            edit = dict(coverage="PARTIALLY_COVERED", reason="Update.", global_summary="Replacement.",
                        scenes={"hallway": dict(events=[
                            dict(id=ref, start_frame=64, end_frame=70, event="New details.")])})
            with self.assertRaises(ValueError):
                apply_edit(SingleCallModel(edit), self.memory, 64, self.images)
            self.assertEqual(self.memory.data, before)
            self.assertEqual(self.memory.last_frame, 63)

    def test_a_new_declared_event_id_is_opaque(self):
        self.memory.update(nested_clip(), 0, 63)
        edit = dict(coverage="NOT_COVERED", reason="A new activity.", scenes={
            "hallway": dict(events=[dict(id="0:2", start_frame=64, end_frame=89, event="A meeting.")],
                entities={"person": dict(observations=[dict(event_id="0:2", frame=70, relation="at", reference="door")])})})
        log = apply_edit(SingleCallModel(edit), self.memory, 64, self.images)
        self.assertEqual(log["added_event_ids"], ["64:0"])
        self.assertEqual(self.memory.data["scenes"]["hallway"]["entities"]["person"]["observations"][0]["event_id"], "64:0")

    def test_distinct_entity_ids_are_never_merged_by_display_name(self):
        raw = nested_clip()
        rug = raw["scenes"]["hallway"]["entities"].pop("rug")
        rug["entity"] = "Woven rug"
        raw["scenes"]["hallway"]["entities"] = {"woven_rug": rug, "woven rug": deepcopy(rug)}
        self.memory.update(raw, 0, 63)
        self.assertEqual(list(self.memory.data["scenes"]["hallway"]["entities"]), ["woven_rug", "woven rug"])
        self.assertEqual(self.memory.data["scenes"]["hallway"]["entities"]["woven_rug"]["entity"], "Woven rug")

    def test_reuse_id_allows_display_name_to_change(self):
        self.memory.update(nested_clip(), 0, 63)
        edit = dict(coverage="PARTIALLY_COVERED", reason="A clearer view identifies a woven rug.",
                    scenes={"hallway": dict(events=[dict(id="0:1", start_frame=64, end_frame=79,
                                                        event="A rug is visible by the stairs.")],
                        entities={"rug": dict(entity="Woven rug", observations=[
                            dict(frame=66, event_id="0:1", relation="on", reference="floor")])})})
        self.memory.update(edit, 64, 127)
        rug = self.memory.data["scenes"]["hallway"]["entities"]["rug"]
        self.assertEqual(rug["entity"], "Woven rug")
        self.assertEqual([o["frame"] for o in rug["observations"]], [12, 66])
        self.assertEqual(self.memory.data["change_log"], [])

    def test_open_aspects_keep_distinct_timelines_and_values(self):
        raw = nested_clip()
        rows = raw["scenes"]["hallway"]["entities"]["rug"]["observations"]
        for frame, aspect, relation, value in [
                (13, "contents", "contains", "toys"),
                (14, "types", "includes", "plush toys"),
                (15, "  CONTENTS ", "contains", "books"),
                (16, "图案", "是", "条纹")]:
            rows.append(dict(rows[0], frame=frame, aspect=aspect, relation=relation, reference=value))
        apply_edit(SingleCallModel(raw), self.memory, 0, self.images)
        history = self.memory.data["scenes"]["hallway"]["entities"]["rug"]["observations"]
        self.assertEqual([o["aspect"] for o in history], ["location", "contents", "types", "  CONTENTS ", "图案"])
        self.assertEqual(self.memory.data["change_log"], [])

    def test_scene_mismatch_does_not_trigger_reassignment(self):
        raw = nested_clip()
        obs = raw["scenes"]["hallway"]["entities"]["rug"]["observations"][0]
        obs["scene"] = "floor"
        obs["frame"] = 8
        with self.assertRaisesRegex(ValueError, "Scene mismatch"):
            apply_edit(SingleCallModel(raw), self.memory, 0, self.images)
        obs["frame"] = 12
        with self.assertRaisesRegex(ValueError, "Scene mismatch"):
            apply_edit(SingleCallModel(raw), self.memory, 0, self.images)
        self.assertEqual(self.memory.data, Memory().data)

    def test_aspect_requires_nonempty_text_when_supplied(self):
        for value in (None, "", "   ", 1, [], {}):
            raw = nested_clip()
            raw["scenes"]["hallway"]["entities"]["rug"]["observations"][0]["aspect"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "aspect"):
                apply_edit(SingleCallModel(raw), self.memory, 0, self.images)
            self.assertEqual(self.memory.last_frame, -1)

    def test_prompt_template_is_a_valid_nested_delta(self):
        sample, _ = json.JSONDecoder().raw_decode(DECISION_FORMAT.replace("INTEGER", "0"))
        sample["coverage"] = "NOT_COVERED"
        self.assertEqual(set(sample), set(self.memory.data) | {"coverage", "reason"})
        apply_edit(SingleCallModel(sample), self.memory, 0, self.images)
        self.assertTrue(self.memory.data["scenes"]["scene name"]["entities"])

    def test_cannot_link_new_evidence_to_a_previous_clips_event(self):
        self.memory.update(nested_clip(), 0, 63)
        before = deepcopy(self.memory.data)
        raw = dict(coverage="PARTIALLY_COVERED", reason="New sighting.", global_summary="",
                   scenes={"hallway": dict(events=[], entities={"rug": dict(entity="rug", observations=[
                       dict(frame=65, event_id="0:1", relation="on", reference="stairs")])})},
                   change_log=[])
        with self.assertRaisesRegex(ValueError, "Unknown event_id"):
            apply_edit(SingleCallModel(raw), self.memory, 64, self.images)
        self.assertEqual(self.memory.data, before)
        self.assertEqual(self.memory.last_frame, 63)

    def test_response_uses_memory_schema_and_local_links_are_remapped(self):
        raw = nested_clip()
        original = deepcopy(raw)
        log = apply_edit(SingleCallModel(raw), self.memory, 0, self.images)
        self.assertEqual(raw, original)
        self.assertEqual(set(raw) - {"coverage", "reason"}, set(self.memory.data))
        self.assertEqual(log["event_ids"], ["0:0", "0:1"])
        data = self.memory.data
        self.assertEqual(data["global_summary"], "The camera starts in a bathroom. A hallway comes into view.")
        self.assertEqual(data["scenes"]["bathroom"]["entities"], {})
        event = data["scenes"]["hallway"]["events"][0]
        self.assertEqual(event["id"], "0:1")
        self.assertNotIn("entities", event)
        self.assertNotIn("entities", data)
        self.assertEqual(data["scenes"]["hallway"]["entities"]["rug"]["observations"][0]["event_id"], "0:1")
        self.assertEqual(data["change_log"], [])
        # In a fresh memory, the stored structure is itself a valid update.
        restored = Memory()
        restored.update(dict(data, coverage="NOT_COVERED", reason="Replay"), 0, 63)
        self.assertEqual(restored.data, data)

    def test_only_model_reported_changes_are_stored(self):
        raw = nested_clip()
        raw["change_log"] = [dict(frame=-5, change="A door opens.")]
        with self.assertRaisesRegex(ValueError, "Change frame"):
            apply_edit(SingleCallModel(raw), self.memory, 0, self.images)
        raw["change_log"][0]["frame"] = 10
        apply_edit(SingleCallModel(raw), self.memory, 0, self.images)
        self.assertEqual(self.memory.data["change_log"], raw["change_log"])

    def test_next_clip_gets_the_committed_structure_and_can_reuse_local_ids(self):
        self.memory.update(nested_clip(), 0, 63)
        before = deepcopy(self.memory.data)
        update = dict(coverage="PARTIALLY_COVERED", reason="Rug moved.", global_summary="",
                      scenes={"hallway": dict(description="", events=[
                          dict(id="h", start_frame=64, end_frame=70, event="Rug on stairs.")],
                          entities={"rug": dict(entity="rug", observations=[
                              dict(frame=69, event_id="h", aspect="location",
                                   relation="on", reference="stairs")])})}, change_log=[])
        model = SingleCallModel(update)
        apply_edit(model, self.memory, 64, self.images)
        self.assertEqual(model.calls[0][1]["memory"], before)
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(self.memory.data["scenes"]["hallway"]["description"], "A door.")
        history = self.memory.data["scenes"]["hallway"]["entities"]["rug"]["observations"]
        self.assertEqual([o["event_id"] for o in history], ["0:1", "64:0"])
        self.assertEqual(self.memory.data["change_log"], [])

    def test_invalid_references_never_create_or_reassign_events(self):
        for cause in ("gap", "transition", "unique_match", "shared_id"):
            raw = nested_clip()
            event = raw["scenes"]["hallway"]["events"][0]
            obs = raw["scenes"]["hallway"]["entities"]["rug"]["observations"][0]
            if cause == "gap":
                event["start_frame"] = 20
                obs["event_id"] = "12:0"
            elif cause == "transition":
                obs.update(scene="bathroom", event_id="h", frame=10)
            elif cause == "unique_match":
                obs["event_id"] = "missing"
            else:
                raw["scenes"]["office"] = deepcopy(raw["scenes"]["bathroom"])
                obs["event_id"] = "b"
            with self.subTest(cause=cause), self.assertRaises(ValueError):
                apply_edit(SingleCallModel(raw), self.memory, 0, self.images)
            self.assertEqual(self.memory.data, Memory().data)
            self.assertEqual(self.memory.last_frame, -1)

    def test_shared_local_ids_use_scene_and_never_guess(self):
        raw = nested_clip()
        raw["scenes"]["bathroom"]["events"][0]["id"] = "h"
        raw["scenes"]["bathroom"]["entities"]["rug"] = dict(description="Blue mat.", observations=[
            dict(event_id="h", frame=3, relation="by", reference="sink")])
        apply_edit(SingleCallModel(raw), self.memory, 0, self.images)
        scenes = self.memory.data["scenes"]
        for key, ref in (("hallway", "0:1"), ("bathroom", "0:0")):
            row, = scenes[key]["entities"]["rug"]["observations"]
            self.assertEqual(row["event_id"], ref)
            self.assertNotIn("scene", row)
        before = deepcopy(scenes)
        edit = dict(coverage="PARTIALLY_COVERED", reason="The hallway rug is rolled up.",
                    scenes={"hallway": dict(events=[], entities={"rug": dict(observations=[
                        dict(frame=70, relation="state", reference="rolled up")])})})
        log = apply_edit(SingleCallModel(edit), self.memory, 64, self.images)
        scenes = self.memory.data["scenes"]
        self.assertEqual((log["outcome"], log["event_ids"]), ("committed", []))
        self.assertEqual(scenes["bathroom"], before["bathroom"])
        self.assertEqual(scenes["hallway"]["events"], before["hallway"]["events"])
        history = scenes["hallway"]["entities"]["rug"]["observations"]
        self.assertEqual([row["frame"] for row in history], [12, 70])
        self.assertNotIn("event_id", history[-1])

    def test_standalone_entities_and_explicit_identity_across_scenes(self):
        def view(place, frame):
            return dict(coverage="NOT_COVERED", reason="A person in view.",
                        scenes={place: dict(entities={"person": dict(instance_id="guide",
                            observations=[dict(frame=frame, relation="state", reference="seated")])})})
        for place, frame in (("hall", 0), ("room", 64)):
            log = apply_edit(SingleCallModel(view(place, frame)), self.memory, frame, self.images)
            self.assertEqual(log["outcome"], "committed")
            scene = self.memory.data["scenes"][place]
            self.assertEqual(scene["events"], [])
            self.assertEqual(scene["entities"]["person"]["instance_id"], "guide")
            self.assertEqual(len(scene["entities"]["person"]["observations"]), 1)
        self.assertIsNone(self.memory.last_event)

    def test_global_or_event_entity_tables_are_rejected(self):
        for root in (True, False):
            raw = nested_clip()
            target = raw if root else raw["scenes"]["hallway"]["events"][0]
            target["entities"] = raw["scenes"]["hallway"].pop("entities")
            with self.assertRaisesRegex(ValueError, "entities"):
                apply_edit(SingleCallModel(raw), self.memory, 0, self.images)
            self.assertEqual(self.memory.data, Memory().data)

    def test_invalid_links_and_out_of_clip_frames_are_atomic(self):
        for problem in ("duplicate", "dangling", "scene", "frame", "summary", "mixed"):
            raw = nested_clip()
            obs = raw["scenes"]["hallway"]["entities"]["rug"]["observations"][0]
            if problem == "duplicate":
                records = raw["scenes"]["bathroom"]["events"]
                records.append(deepcopy(records[0]))
            elif problem == "dangling":
                obs["event_id"] = "missing"
            elif problem == "scene":
                obs["scene"] = "bathroom"
            elif problem == "frame":
                obs["frame"] = 64
            elif problem == "summary":
                raw["global_summary"] = []
            elif problem == "mixed":
                raw["events"] = []
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                apply_edit(SingleCallModel(raw), self.memory, 0, self.images)
            self.assertEqual(self.memory.data, Memory().data)
            self.assertEqual(self.memory.last_frame, -1)

    def test_structured_no_write_and_summary_only(self):
        self.memory.update(nested_clip(), 0, 63)
        before = deepcopy(self.memory.data)
        empty = dict(coverage="FULLY_COVERED", reason="Same hallway.", global_summary="",
                     scenes={}, change_log=[])
        log = apply_edit(SingleCallModel(empty), self.memory, 64, self.images)
        self.assertEqual(log["outcome"], "skipped")
        self.assertEqual(self.memory.data, before)
        update = dict(empty, coverage="PARTIALLY_COVERED", reason="The tour ends.",
                      global_summary="The tour ends.")
        log = apply_edit(SingleCallModel(update), self.memory, 128, self.images[:2])
        self.assertEqual((log["outcome"], log["event_ids"]), ("committed", []))
        self.assertEqual(self.memory.data["global_summary"], "The tour ends.")
        self.assertEqual(self.memory.data["scenes"], before["scenes"])
