"""Transactional, scene-local compaction tests."""
from copy import deepcopy
import unittest

from memory.batch_memory import commit_group
from memory.bounded_memory import (COMPRESSION_PROMPT, REVIEW_PROMPT, SHORTEN_PROMPT, MemoryCapacityError, checked_plan,
                            compact_scene, fit_memory, plan_stopper, publish_batch)
from inference.constrained_output import Prefix
from inference.inference_options import InferenceOptions
from memory.memory_pipeline import Memory, compact_json, empty_scene, memory_text
from evaluation.summarize_vsr import stage_times
from tests.test_batch_memory import times


def history():
    memory = Memory()
    hall = dict(empty_scene(), description="Ceiling lights and pale walls. " * 24)
    hall["events"] = [dict(id="0:0", start_frame=0, end_frame=10, event="A person passes.", phases={}),
                      dict(id="0:1", start_frame=10, end_frame=25, event="A hallway view.", phases={})]
    hall["entities"] = {
        "hat":dict(description="Red hat", observations=[dict(frame=5, relation="on", reference="head", event_id="0:0")]),
        "coat":dict(description="Green coat", instance_id="coat-1",
                    observations=[dict(frame=6, relation="on", reference="hook")]),
        "floor":dict(description="Stone", observations=[dict(frame=8, relation="state", reference="dry")])}
    memory.data["global_summary"] = "A tour through a hallway and a kitchen."
    memory.data["change_log"] = [dict(frame=5, change="A visitor enters the hall.")]
    memory.data["scenes"] = {"hall":hall,"kitchen":dict(deepcopy(hall), events=[], entities={})}
    memory.last_frame = 63
    return memory


def choice(name="hall"):
    return dict(scene=name, sentence="The hallway has pale walls.",
                keep_entities=["hat"] if name == "hall" else [], keep_events=[])


def plan(rows):
    return dict(protect=[{k:r[k] for k in ("scene","keep_entities","keep_events")} for r in rows],
                compress=[{k:r[k] for k in ("scene","sentence")} for r in rows])


class MockModel:
    def __init__(self, budget, plans):
        self.options = InferenceOptions(quantization="bf16",memory_token_budget=budget)
        self.plans = iter(plans)
        self.calls = 0

    def count_tokens(self, memory):
        # Proxy for deterministic boundary checks, production uses the tokenizer.
        return len(memory_text(memory))

    def ask(self, prompt, request, *, template, validate, evidence_frames=None):
        self.last_timing = dict(times(1), tag=prompt[:10])
        if prompt == COMPRESSION_PROMPT:
            self.calls += 1
            return validate(plan(next(self.plans)))
        if prompt in (REVIEW_PROMPT, SHORTEN_PROMPT):
            self.calls += 1
            return validate(dict(compress=next(self.plans)))
        return validate(dict(coverage="PARTIALLY_COVERED", reason="layout",
                             scenes={"kitchen":dict(description="A kitchen with stoves.")}))


class BudgetTest(unittest.TestCase):
    def test_no_extra_generation_at_exact_limit_or_disabled(self):
        m = history().data
        model = MockModel(0, [])
        for budget in (0,model.count_tokens(m),model.count_tokens(m)+1):
            result, stats = fit_memory(model,m,budget)
            self.assertIs(result,m)
            self.assertEqual(model.calls,0)

    def test_earliest_safe_stop_preserves_links_and_history(self):
        m = history().data
        m["scenes"]["kitchen"]["events"] = [dict(id="0:3",start_frame=30,end_frame=40,event="view",phases={})]
        before = deepcopy(m)
        model = MockModel(0, [[choice(), choice("kitchen")]])
        result, stats = fit_memory(model,m,model.count_tokens(m)-20)
        self.assertEqual(stats["scenes"],["hall"])
        self.assertEqual(stats["after_tokens"],model.count_tokens(result))
        self.assertEqual(m,before)
        for k in ("global_summary","change_log"):
            self.assertEqual(result[k],m[k])
        self.assertEqual(result["scenes"]["kitchen"],m["scenes"]["kitchen"])
        hall = result["scenes"]["hall"]
        self.assertEqual(hall["description"],choice()["sentence"])
        self.assertEqual(set(hall["entities"]),{"hat","coat"})
        self.assertEqual(hall["entities"]["hat"],m["scenes"]["hall"]["entities"]["hat"])
        self.assertEqual(hall["events"],m["scenes"]["hall"]["events"][:1])

    def test_batch_commits_only_once_with_costs_isolated(self):
        m = history()
        model = MockModel(1000, [[choice()]])
        pending = dict(clips=[dict(start=64,end=127,feedback="layout",coverage="PARTIALLY_COVERED",
                                   evidence=[dict(frame=83,fact="A stove")])],evaluator=times(1))
        row = commit_group(model,m,pending)
        self.assertEqual(m.last_frame,127)
        self.assertEqual(model.calls,1)
        self.assertNotEqual(row["optimizer"]["tag"], row["compression"]["calls"][0]["tag"])
        self.assertLessEqual(model.count_tokens(m.data),1000)
        qa = dict(batches=[row],clips=[dict(decode_s=1)],qa_timing=times(1))
        self.assertAlmostEqual(stage_times(qa)["update_s"],9 + row["memory_s"])

    def test_unattainable_limit_never_tears_a_commit(self):
        m = history()
        m.data["subtitles"] = [dict(start_frame=0, end_frame=63, cues=[])]
        original = deepcopy(m.__dict__)
        model = MockModel(1, [[], []])
        with self.assertRaises(MemoryCapacityError):
            publish_batch(model,m,dict(coverage="PARTIALLY_COVERED",reason="new",
                                       global_summary="Extended tour."),64,127,1,
                          subtitle_clips=[dict(start_frame=64, end_frame=127, cues=[])])
        self.assertEqual(m.__dict__,original)

    def test_compression_keeps_original_subtitles_outside_semantic_limit(self):
        m = history()
        old = dict(start_frame=0, end_frame=63, cues=[dict(start_s=1, end_s=3, text="quote " * 200)])
        new = dict(start_frame=64, end_frame=127, cues=[dict(start_s=67, end_s=69, text="next")])
        m.data["subtitles"] = [old]
        model = MockModel(1000, [[choice()]])
        budget = model.count_tokens(history().data) - 20
        _, stats, _ = publish_batch(model, m, dict(coverage="FULLY_COVERED", reason="same"),
                                    64, 127, budget, subtitle_clips=[new])
        self.assertTrue(stats["calls"])
        self.assertLessEqual(stats["after_tokens"], budget)
        self.assertGreater(model.count_tokens(m.data), budget)
        self.assertEqual(m.data["subtitles"], [old, new])

    def test_revisit_of_a_one_sentence_scene(self):
        m = history()
        m.data["scenes"]["hall"] = compact_scene(empty_scene(),dict(choice(),keep_entities=[]))
        m.update(dict(coverage="PARTIALLY_COVERED",reason="New object",scenes={
            "hall":dict(entities={"cart":dict(observations=[dict(frame=70,relation="by",reference="door")])})}),
                 64,127)
        self.assertEqual(m.data["scenes"]["hall"]["description"],choice()["sentence"])
        self.assertEqual(m.data["scenes"]["hall"]["entities"]["cart"]["observations"][0]["frame"],70)

    def test_budget_stops_further_scene_generation(self):
        m = history().data
        stop = plan_stopper(MockModel(0, []),dict(memory=m,budget_tokens=len(memory_text(m))-1))
        p = Prefix(dict(schema="compression", memory=m, candidates=["hall","kitchen"],
                        enough=stop))
        self.assertTrue(p.accept('{"protect":[],"compress":[{"scene":"hall","sentence":"An empty hallway."}'))
        self.assertFalse(p.accept(","))
        self.assertTrue(p.accept("]}"))
        self.assertEqual(p.mode,"done")

    def test_review_absorbs_only_named_records(self):
        m = history().data
        row = dict(scene="hall",sentence="A long hallway with a stone floor.",
                   ordinary_entities=["floor"],ordinary_events=["0:1"])
        parser = Prefix(dict(schema="review", memory=m, candidates=["hall"]))
        self.assertFalse(parser.accept('{"compress":[]}'))
        self.assertFalse(parser.accept(compact_json(dict(compress=[dict(row,ordinary_events=["42"])]))))
        self.assertTrue(parser.accept(compact_json(dict(compress=[row]))))
        model = MockModel(0,[[],[row]])
        updated,stats = fit_memory(model,m,model.count_tokens(m)-10)
        self.assertEqual(len(stats["calls"]),2)
        self.assertEqual(set(updated["scenes"]["hall"]["entities"]),{"hat","coat"})
        self.assertEqual(updated["scenes"]["hall"]["events"],m["scenes"]["hall"]["events"][:1])

    def test_last_pass_changes_only_descriptions_and_counts_actual_savings(self):
        m = history().data
        description = "A long pale hallway with stone flooring, ceiling lights, wide windows and oak doors."
        m["scenes"]["hall"]["description"] = description
        before = deepcopy(m)
        row = dict(scene="hall", sentence="A pale hallway.")
        review = dict(row, sentence=description, ordinary_events=[], ordinary_entities=[])
        model = MockModel(0, [[], [review], [row]])
        target = model.count_tokens(m)-33
        updated, stats = fit_memory(model, m, target)
        self.assertTrue(stats["calls"][-1]["descriptions_only"])
        self.assertLessEqual(model.count_tokens(updated), target)
        self.assertEqual(m, before)
        before["scenes"]["hall"]["description"] = row["sentence"]
        self.assertEqual(updated, before)
        parser = Prefix(dict(schema="shorten", memory=m, candidates=["hall"]))
        self.assertFalse(parser.accept('{"compress":[]}'))
        self.assertTrue(parser.accept(compact_json(dict(compress=[row]))))

    def test_grammar_and_validation_are_scene_local(self):
        m = history().data
        names = ["hall","kitchen"]
        def parser():
            return Prefix(dict(memory=m,schema="compression",candidates=names))
        for rows in [[],[choice()],[dict(choice(),keep_events=["0:1"]),choice("kitchen")]]:
            p = parser()
            for c in compact_json(plan(rows)):
                self.assertTrue(p.accept(c))
            self.assertEqual(p.mode,"done")
        for rows in [[choice(),choice()],[choice("imaginary")],[dict(choice(),keep_entities=["hat","hat"])],
                     [dict(choice(),keep_events=["77:9"])],[dict(choice(),sentence="First. Second.")],
                     [dict(choice("kitchen"),keep_entities=["hat"])]]:
            obj = plan(rows)
            self.assertFalse(parser().accept(compact_json(obj)))
            with self.assertRaises(ValueError):
                checked_plan(obj,m,names)
