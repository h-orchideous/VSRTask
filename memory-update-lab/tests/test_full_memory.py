"""Regression checks for scene, event and entity memory."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.evaluate_vsr_batch import reuse_scored_sample

from memory.memory_pipeline import Memory, checked_clip_decision, empty_scene, memory_text


def event(start, end, *observations, scene="office", caption="A desk comes into view."):
    return dict(scene=scene, description="A room with desks.", start_frame=start,
                end_frame=end, event=caption, observations=list(observations))


def sighting(frame, reference, relation="on", entity="cup"):
    return dict(frame=frame, entity=entity, relation=relation, reference=reference)


def decision(*events, coverage="NOT_COVERED"):
    scenes = {}
    for i, item in enumerate(events):
        scene = scenes.setdefault(item["scene"], empty_scene())
        scene["description"] = item["description"]
        ref = f"e{i}"
        scene["events"].append(dict(id=ref, start_frame=item["start_frame"],
                                    end_frame=item["end_frame"], event=item["event"]))
        for row in item["observations"]:
            entity = scene["entities"].setdefault(row["entity"], dict(observations=[]))
            entity["observations"].append(dict(event_id=ref, frame=row["frame"],
                                               relation=row["relation"], reference=row["reference"]))
    return dict(coverage=coverage, reason="Comparison with previous memory", scenes=scenes)


class FullMemoryTest(unittest.TestCase):
    def test_long_history_round_trips_and_preserves_links(self):
        memory = Memory()
        for frame in range(100):
            item = event(frame, frame, sighting(frame, f"shelf {frame}"))
            memory.update(decision(item), frame, frame)
        data = json.loads(memory_text(memory.data))
        events = data["scenes"]["office"]["events"]
        observations = data["scenes"]["office"]["entities"]["cup"]["observations"]
        self.assertEqual([row["event_id"] for row in observations], [e["id"] for e in events])
        self.assertEqual([row["reference"] for row in observations], [f"shelf {i}" for i in range(100)])
        self.assertEqual(data["change_log"], [])

    def test_first_clip_and_no_update(self):
        memory = Memory()
        first = event(0, 5, sighting(4, "desk"))
        result = checked_clip_decision(decision(first), 0, 63, memory.data)
        self.assertEqual(result["coverage"], "NOT_COVERED")
        self.assertEqual(memory.update(result, 0, 63), ["0:0"])
        before = memory_text(memory.data)
        for start, label in [(64, "FULLY_COVERED"), (128, "CONFLICT")]:
            self.assertEqual(memory.update(decision(coverage=label), start, start + 63), [])
            self.assertEqual(memory_text(memory.data), before)

    def test_entity_history_is_ordered_across_scenes_and_aspects(self):
        memory = Memory()
        desk = event(0, 30, sighting(5, "desk"), sighting(6, "desk"), sighting(9, "empty", "state"))
        box = event(31, 50, sighting(37, "box", "inside", "Cup"), scene="Hallway")
        memory.update(decision(box, desk), 0, 63)
        memory.update(decision(event(64, 70, sighting(70, "desk"))), 64, 127)
        data = memory.data
        self.assertEqual(len(data["scenes"]["office"]["events"]), 2)
        self.assertEqual([row["frame"] for row in data["scenes"]["office"]["entities"]["cup"]["observations"]], [5, 6, 9, 70])
        self.assertEqual([row["frame"] for row in data["scenes"]["Hallway"]["entities"]["Cup"]["observations"]], [37])
        self.assertEqual(data["change_log"], [])

    def test_invalid_clip_cannot_partially_commit(self):
        memory = Memory()
        before = memory_text(memory.data)
        for invalid in [decision(event(0, 7), event(20, 23, sighting(24, "desk"))),
                        decision(event(1, 65)), decision(coverage="NOT_COVERED"),
                        decision(event(1, 5), coverage="CONFLICT")]:
            with self.assertRaises(ValueError):
                memory.update(invalid, 0, 63)
            self.assertEqual(memory_text(memory.data), before)
            self.assertEqual(memory.last_frame, -1)


class ResumeTest(unittest.TestCase):
    def test_reuse_requires_the_same_complete_frozen_memory(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "00000002.mp4"
            out = root / "out"
            out.mkdir()
            memory = dict(video=str(video), sample=video.stem, model="test_model",
                          memory_layout="test_layout", memory={"scenes": {"hall": {}}}, committed=True)
            qa = dict(memory, prediction={"answer": "UNKNOWN"}, reference="C", correct=False)
            status = dict(sample=video.stem, status="scored", prediction="UNKNOWN", reference="C", correct=False)
            for suffix, data in [("memory", memory), ("qa", qa), ("status", status)]:
                video.with_suffix(f".{suffix}.json").write_text(json.dumps(data))
            args = video, root, out, "test_layout", Path("test_model"), "current QA prompt"
            self.assertFalse(reuse_scored_sample(*args))
            video.with_suffix(".log").write_text("score")
            self.assertFalse(reuse_scored_sample(*args))
            qa["qa_prompt"] = "old QA prompt"
            video.with_suffix(".qa.json").write_text(json.dumps(qa))
            self.assertFalse(reuse_scored_sample(*args))
            self.assertFalse(list(out.iterdir()))
            qa["qa_prompt"] = "current QA prompt"
            video.with_suffix(".qa.json").write_text(json.dumps(qa))
            self.assertTrue(reuse_scored_sample(*args))
            self.assertTrue(reuse_scored_sample(video, root, root, *args[3:]))
            self.assertEqual(json.loads((out / "00000002.qa.json").read_text()), qa)
            qa["memory"] = {}
            video.with_suffix(".qa.json").write_text(json.dumps(qa))
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                reuse_scored_sample(*args)
