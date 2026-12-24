"""V5 scene-local transcripts survive revisits, covered batches and semantic compression."""
from copy import deepcopy
import unittest

from evaluation.longvideobench import question_prompt
from evaluation.subtitle_ablation import check_placement, separate_cues
from memory import layered, scene_subtitles, scene_timeline
from memory.bounded_memory import publish_batch
from memory.memory_pipeline import empty_scene, memory_text, semantic_memory
from tests.test_bounded_memory import MockModel, choice, history


class SceneSubtitleTest(unittest.TestCase):
    def test_visits_cross_boundaries_and_keep_repeated_quotes(self):
        base = dict(global_summary="walk", scenes={name: empty_scene() for name in "AB"})
        spans = [dict(frame=0, scene="A"), dict(frame=6, scene="B"), dict(frame=11, scene="A")]
        one = dict(frame=5, start_s=3, end_s=7.2, text="Look here")
        two = dict(frame=7, start_s=7.3, end_s=8.2, text="Look here")
        first = scene_subtitles.attach(dict(scenes={}), base, [dict(cues=[one, two])], spans, 0, 63)
        before = deepcopy(first)
        later = [dict(frame=64, scene="A")]
        three = dict(frame=64, start_s=63.95, end_s=64.2, text="[Applause]")
        final = scene_subtitles.attach(first, semantic_memory(first), [dict(cues=[three])], later, 64, 80)
        self.assertEqual(first, before)
        self.assertEqual(semantic_memory(final), base)
        a, b = final["scenes"].values()
        self.assertEqual(a["subtitles"], [one, three])
        self.assertEqual(b["subtitles"], [two])
        self.assertEqual(a["time_ranges"], [dict(start_frame=0, end_frame=5), dict(start_frame=11, end_frame=80)])
        self.assertEqual(b["time_ranges"], [dict(start_frame=6, end_frame=10)])
        prompt = question_prompt(final, "Which?", ["a", "b", "c"], 1)
        self.assertTrue(prompt.startswith(scene_subtitles.QA))
        self.assertEqual(prompt.count("Look here"), 2)
        self.assertEqual(prompt.count("[Applause]"), 1)
        self.assertNotIn("timeline", prompt)
        self.assertEqual(check_placement(final, separate_cues(final)), 3)
        report = dict(prompt_version=layered.VERSION, memory_layout=layered.LAYOUT, memory=final,
                      clips=[dict(evidence=[dict(frame=i) for i in (2, 6, 11, 68)])],
                      batches=[dict(start=0, end=63, scene_spans=spans, subtitle_count=2),
                               dict(start=64, end=80, scene_spans=later, subtitle_count=1)])
        scene_timeline.audit(report)
        index = {c["frame"]: [c] for c in (one, two, three)}
        scene_subtitles.check_transcript(final, index)
        with self.assertRaisesRegex(ValueError, "source transcript"):
            scene_subtitles.check_transcript(final, {**index, 7: [dict(two, text="edited")]})
        b["subtitles"].insert(0, a["subtitles"].pop(0))
        with self.assertRaisesRegex(ValueError, "misplaced"):
            scene_timeline.audit(report)

    def test_compression_and_covered_revisit_leave_previous_speech_intact(self):
        m = history()
        m.data.pop("change_log")
        old = dict(frame=12, start_s=12, end_s=13, text="History " * 300)
        new = dict(frame=70, start_s=70, end_s=71, text="New quote")
        hall = m.data["scenes"]["hall"]
        hall.update(time_ranges=[dict(start_frame=0, end_frame=63)], subtitles=[old])
        prior = deepcopy(hall)
        model = MockModel(0, [[choice()]])
        budget = model.count_tokens(semantic_memory(m.data)) - 20
        decision = dict(coverage="FULLY_COVERED", reason="same", layers={},
                        scene_spans=[dict(frame=64, scene="hall")])
        _, stats, _ = publish_batch(model, m, decision, 64, 127, budget, subtitle_clips=[dict(cues=[new])])
        self.assertEqual(hall, prior)
        self.assertTrue(stats["calls"])
        self.assertEqual(m.data["scenes"]["hall"]["subtitles"], [old, new])
        self.assertEqual(stats["after_tokens"], model.count_tokens(semantic_memory(m.data)))
        self.assertNotIn("History", memory_text(semantic_memory(m.data)))

    def test_no_transcript_and_no_visual_timeline_for_silent_video(self):
        sem = dict(global_summary="a room", scenes={"room": empty_scene()})
        new = scene_subtitles.attach(dict(scenes={}), sem, [], [dict(frame=0, scene="room")], 0, 63)
        self.assertNotIn("timeline", memory_text(new))
        self.assertNotIn("subtitles", memory_text(new))
        self.assertEqual(semantic_memory(new), sem)
