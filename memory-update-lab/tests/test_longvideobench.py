import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.longvideobench import subtitle_map, validation, question_prompt
from evaluation.evaluate_lvb import audit_answers, resume_scored, summarize, write
from evaluation.paired_lvb import metrics
from memory.memory_pipeline import empty_memory


class LongVideoBenchTest(unittest.TestCase):
    def test_resume_rejects_setting_changes_and_leaves_failed_video_unscored(self):
        with TemporaryDirectory() as directory:
            source, out = Path(directory), Path(directory) / "resumed"
            out.mkdir()
            config = dict(dataset="root", split="validation", smoke=False, question_ids=["q"],
                          fps=1, subtitles=True, model="model", inference={}, update_mode="mode",
                          qa_prompt="choose")
            write(source / "run.json", config)
            write(source / "v.status.json", dict(video_id="v", status="failed"))
            write(source / "v.partial.json", dict(last_frame=255))
            self.assertEqual(resume_scored(source, out, config, {}, {}), (set(), {"v"}))
            self.assertEqual(list(out.iterdir()), [])
            with self.assertRaisesRegex(ValueError, "different fps"):
                resume_scored(source, out, dict(config, fps=2), {}, {})
            with self.assertRaisesRegex(ValueError, "prompt_version"):
                resume_scored(source, out, dict(config, prompt_version="v3"), {}, {})

    def test_paired_gain_loss_and_wrong_to_wrong(self):
        pairs = [("C","A"), ("B","A"), ("A","B"), ("B","C")]
        report = metrics([dict(reference="A", v2=old, v3=new) for old, new in pairs])
        self.assertEqual((report["gained"], report["lost"]), (2, 1))
        self.assertEqual(report["delta_pp"], 25)

    def test_subtitle_offsets_and_no_duplicate_across_clips(self):
        lines = [dict(start="00:00:00.000", end="00:00:01.100", line="outside"),
                 dict(timestamp=[10.1, 10.4], text="start"),
                 dict(start="00:01:12.300", end="00:01:15.700", line="boundary"),
                 dict(timestamp=[75.5, None], text="last"),
                 dict(timestamp=[80.0, 81.0], text="outside")]
        self.assertEqual(subtitle_map(lines, 10, 67, range(67)),
                         {0: "start", 64: "boundary", 66: "last"})

    def test_question_fields_and_labels_do_not_enter_video_metadata(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ("videos", "subtitles"):
                (root / folder).mkdir()
                (root / folder / "file").write_text("ok")
            row = dict(video_id="@abc", video_path="file", subtitle_path="file",
                       duration=2.3, starting_timestamp_for_subtitles=4, question="query",
                       candidates=list("abcde"), correct_choice=4, position=[123])
            path = root / "lvb_val.json"
            path.write_text(json.dumps([dict(row, id="one"), dict(row, id="two")]))
            videos, questions = validation(root)
            self.assertEqual(len(videos), 1)
            self.assertEqual(len(questions["@abc"]), 2)
            self.assertEqual(set(videos["@abc"]), {"video_path", "subtitle_path", "duration",
                                                     "starting_timestamp_for_subtitles"})
            path.write_text(json.dumps([dict(row, id="one", correct_choice=5)]))
            with self.assertRaises(ValueError):
                validation(root)

    def test_dynamic_options(self):
        for n in (3, 4, 5):
            prompt = question_prompt(empty_memory(), "query", list("abcde")[:n], 1)
            self.assertIn("query", prompt)
            self.assertEqual(prompt.split("query\n")[-1].splitlines(),
                             ["A. a", "B. b", "C. c", "D. d", "E. e"][:n])

    def test_scoring_uses_zero_based_reference_and_valid_letters(self):
        shared = dict(id="id", candidates=list("abcde"), question="query")
        row = dict(shared, video_id="v", correct_choice=4)
        record = dict(shared, prediction="E", reference="E", correct=True,
                      probabilities=dict(A=.1, B=.1, C=.1, D=.1, E=.6))
        audit_answers("v", [record], [row])
        for invalid in (dict(reference="D"), dict(prediction="C"), dict(correct=False),
                        dict(probabilities=dict(A=.5, E=.5))):
            with self.assertRaises(ValueError):
                audit_answers("v", [dict(record, **invalid)], [row])

    def test_score_each_question_once_and_reject_partial_run(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write(root / "run.json", dict(videos=2, question_ids=["a", "b", "c"]))
            timing = dict(read_s=1, update_s=2, qa_s=.1, total_s=3.1, retry_s=0, wall_s=4)
            for key, ids in [("v1", ["a", "b"]), ("v2", ["c"])]:
                write(root / f"{key}.status.json", dict(status="scored", video_id=key, timing=timing))
                write(root / f"{key}.qa.json", dict(answers=[
                    dict(id=i, correct=i != "b", duration_group=15, category="cat", level=1)
                    for i in ids]))
                summary = summarize(root)
                self.assertEqual(summary["complete"], key == "v2")
            self.assertEqual(summary["accuracy"], 2/3)
            write(root / "v2.qa.json", dict(answers=[dict(id="b")]))
            with self.assertRaises(ValueError):
                summarize(root)
