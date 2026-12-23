"""The model view must be lossless and separate from evidence on disk."""
import json
import unittest
from copy import deepcopy
from memory.memory_pipeline import empty_memory, empty_scene, memory_text, observation_runs, expand_observations


def row(frame, **extra):
    obs = dict(frame=frame, event_id="0:0", relation="on", reference="a  blue desk", aspect="location")
    obs.update(extra)
    return obs


def expand(items):
    for item in items:
        if "frame" in item:
            yield item
        else:
            fields = dict(item)
            start, end = fields.pop("start_frame"), fields.pop("end_frame")
            for frame in range(start, end + 1):
                yield dict(fields, frame=frame)


class ModelInputTest(unittest.TestCase):
    def test_ranges_preserve_gaps_and_exact_values(self):
        obs = [row(i) for i in (0, 1, 2, 4, 5, 7)]
        result = list(observation_runs(obs))
        self.assertEqual([(o["start_frame"], o["end_frame"]) for o in result[:2]], [(0, 2), (4, 5)])
        self.assertEqual(result[-1], obs[-1])
        self.assertEqual(list(expand(result)), obs)
        self.assertEqual(list(observation_runs([])), [])

    def test_any_changed_field_or_order_blocks_coalescing(self):
        for change in [dict(event_id="0:1"), dict(relation="under"), dict(reference="a blue desk"),
                       dict(aspect="state"), dict(other="tag")]:
            obs = [row(12), row(13, **change), row(14)]
            self.assertEqual(list(observation_runs(obs)), obs)
        for seq in ((2, 2), (4, 3), (4, 7)):
            obs = list(map(row, seq))
            self.assertEqual(list(observation_runs(obs)), obs)

    def test_memory_text_retains_labels_and_evidence(self):
        data = empty_memory()
        data["global_summary"] = '中文  text "quoted"'
        for name, frames in (("room", (62, 63, 64)), ("office", (65, 66))):
            scene = data["scenes"][name] = empty_scene()
            scene["entities"]["book"] = dict(description="书", observations=list(map(row, frames)))
        before = deepcopy(data)
        text = memory_text(data)
        self.assertNotIn('": ', text)
        restored = json.loads(text)
        for scene in restored["scenes"].values():
            book = scene["entities"]["book"]
            self.assertEqual(len(book["observations"]), 1)
            book["observations"] = list(expand(book["observations"]))
        self.assertEqual(restored, before)
        self.assertEqual(data, before)

    def test_echoed_runs_do_not_overwrite_history_or_duplicate_rows(self):
        history = [row(5), row(6)]
        echoed = list(observation_runs(history))
        updates = list(observation_runs([row(64), row(65)]))
        self.assertEqual(list(expand_observations(echoed + updates, history, 64, 127)), [row(64), row(65)])
        for invalid in (dict(echoed[0], reference="new"), dict(updates[0], end_frame=128), dict(updates[0], frame=64)):
            with self.assertRaises(ValueError):
                list(expand_observations([invalid], history, 64, 127))
