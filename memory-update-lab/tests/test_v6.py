"""V6 alignment, retrieval, evidence isolation and evaluation integrity."""

import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from evaluation.v6_qa import digest, score
from evaluation.evaluate_lvb import write
from memory import v6
from memory.v6_retrieval import Index


def row(start, end, text):
    return dict(frame=start, end_frame=end, fact=text, at_limit=False)


class TestEvidence(unittest.TestCase):
    def test_short_last_clip_and_frozen_history(self):
        def run(speech, n):
            inputs = []

            def fake(model, images, start, prior):
                inputs.append((start, len(images), prior))
                return [
                    row(i, min(i + 3, start + len(images) - 1), f"view {i}")
                    for i in range(start, start + len(images), 4)
                ]

            stream = [(s, list(range(s, min(n, s + 64))), 0.1) for s in range(0, n, 64)]
            with patch.object(v6, "describe", fake):
                memory, updates = v6.capture(
                    None, stream, speech, Event(), lambda *args: None
                )
            self.assertEqual(updates[-1]["end"], n - 1)
            self.assertEqual(
                sum(v["end_frame"] - v["frame"] + 1 for v in memory["scenes"].values()),
                n,
            )
            return inputs, memory

        for n in (1, 64, 65, 127, 128, 192, 193, 255, 256):
            self.assertTrue(run({}, n)[0])
        cues = {63: [dict(start_s=62.6, end_s=64.1, text="keep me")]}
        inputs, mem = run(cues, 193)
        self.assertEqual(inputs, run({}, 193)[0])
        self.assertEqual(
            inputs, [(0, 64, ""), (64, 128, "view 60"), (192, 1, "view 188")]
        )
        self.assertEqual(mem["scenes"]["60"]["subtitles"][0]["text"], "keep me")
        self.assertEqual(mem["scenes"]["64"]["subtitles"], [])

    def test_quote_and_visual_retrieval(self):
        scenes = {}
        cue = dict(start_s=8, end_s=9, text="he takes the yellow cup")
        v6.publish(
            scenes,
            [
                row(i, i + 3, "wooden door" if i == 4 else "red carpet")
                for i in range(0, 48, 4)
            ],
            {8: [cue]},
        )
        ix = Index(dict(scenes=scenes))
        self.assertEqual(ix.locate("says ‘HE takes the yellow cup!’"), [2])
        self.assertEqual(ix.rank("wooden door", 1), [1])
        method, indices = ix.select("when he takes the yellow cup", ["A", "B", "C"])
        self.assertEqual(method, "quote")
        self.assertTrue({1, 2, 3}.issubset(indices))
        self.assertEqual(ix.render(indices).count(cue["text"]), 1)
        with self.assertRaises(ValueError):
            v6.publish(scenes, [row(49, 50, "missing frame")], {})

    def test_score_requires_complete_matching_frozen_source(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            f = folder / "test.memory.json"
            write(f, dict(example=1))
            q = dict(
                video_id="test",
                id="test_0",
                question="which?",
                candidates=["a", "b", "c"],
                correct_choice=2,
                question_category="example",
            )
            record = dict(
                video_id="test",
                sha256=digest(f),
                predictions=[
                    dict(prediction="C", probabilities={"A": 0.2, "B": 0.3, "C": 0.5})
                ],
            )
            write(folder / "test.predictions.json", record)
            score(folder, folder, ["test"], {"test": [q]})
            with self.assertRaises(ValueError):
                score(folder, folder, ["test"], {"test": [q, q]})
            write(f, dict(example=2))
            with self.assertRaisesRegex(ValueError, "changed"):
                score(folder, folder, ["test"], {"test": [q]})
