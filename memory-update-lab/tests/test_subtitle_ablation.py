import json
import unittest
from copy import deepcopy

from evaluation.longvideobench import question_prompt
from evaluation.subtitle_ablation import PROMPT, check_placement, separate_cues


class LayoutTest(unittest.TestCase):
    def test_equal_input_except_for_placement(self):
        def scene(t):
            return dict(
                events=[],
                entities={},
                time_ranges=[],
                timeline=[
                    dict(
                        start_frame=t, end_frame=t, visual="person", subtitle_ids=[0, 1]
                    )
                ],
                subtitles=[
                    dict(
                        frame=t,
                        start_s=t,
                        end_s=t + 0.3,
                        text="same",
                        nearby_frames=[t, t + 1],
                    )
                ]
                * 2,
            )

        m = dict(global_summary="walk", scenes={"second": scene(4), "first": scene(1)})
        original = deepcopy(m)
        table = separate_cues(m)
        self.assertEqual(check_placement(m, table), 4)
        self.assertEqual(m, original)
        self.assertEqual([c["frame"] for c in table["cues"]], [1, 1, 4, 4])
        for view in (m, table):
            prompt = question_prompt(
                view, "query", ["Q", "R", "S"], 1, instruction=PROMPT
            )
            self.assertTrue(prompt.startswith(PROMPT))
            self.assertEqual(prompt.count('"same"'), 4)
            payload, _ = json.JSONDecoder().raw_decode(
                prompt.split("Frozen memory: ")[1]
            )
            self.assertEqual("cues" in payload, view is table)
        table["cues"].pop()
        with self.assertRaisesRegex(ValueError, "Different evidence"):
            check_placement(m, table)
