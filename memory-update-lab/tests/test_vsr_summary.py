"""Partial scores must never enter a complete report."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from memory.memory_pipeline import LAYOUT, Memory
from evaluation.summarize_vsr import summarize


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.memory = Memory()

    def test_summary_checks_full_coverage_and_does_not_score_partial(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            video = folder / "0.mp4"
            clip = dict(start=0,end=63,images=64,outcome="committed")
            report = dict(video=str(video),sample="0",clips=[clip],last_frame=63,
                          memory_layout=LAYOUT,memory=self.memory.data,committed=True)
            partial = folder / "0.partial.json"
            partial.write_text(json.dumps(report))
            running = summarize(folder, [(video, 65)], running=True)
            self.assertIsNone(running["accuracy"])
            partial.rename(folder / "0.memory.json")
            status = dict(sample="0",status="scored",prediction="B",reference="C",correct=False)
            (folder / "0.status.json").write_text(json.dumps(status))
            (folder / "0.qa.json").write_text(json.dumps(dict(report,prediction=dict(answer="B"),reference="C",correct=False)))
            with self.assertRaisesRegex(ValueError, "Incomplete video"):
                summarize(folder, [(video,65)])
            self.assertEqual(summarize(folder, [(video,64)])["accuracy"],0)
