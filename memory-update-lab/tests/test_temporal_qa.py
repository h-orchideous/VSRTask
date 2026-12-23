"""Frame ordering is checked only after video memory has been frozen."""
from copy import deepcopy
import unittest

from inference.constrained_output import Prefix
from memory.memory_pipeline import compact_json, empty_memory, empty_scene
from evaluation.temporal_qa import (allowed_answers, checked_temporal_answer, evidence_timeline,
                         citation_index, option_orders, order_costs)


class TemporalQATest(unittest.TestCase):
    def setUp(self):
        self.orders = option_orders(["A. Table, Sink, Bin, Stove", "B. Table, Sink, Stove, Bin",
                                     "C. Stove, Sink, Bin, Table", "D. Bin, Stove, Sink, Table"])
        self.memory = empty_memory()
        for scene, frame, ref in [("Dining", 334, "Table"), ("Kitchen", 160, "Sink")]:
            block = empty_scene()
            block["entities"]["roses"] = dict(description="red roses", observations=[
                dict(frame=frame, relation="on", reference=ref)])
            self.memory["scenes"][scene] = block
        self.timeline = evidence_timeline(self.memory)
        self.sightings = [dict(evidence_id="334.1", place="Table"), dict(evidence_id="160.1", place="Sink")]

    def parser(self):
        return Prefix(dict(schema="temporal", memory=self.memory, timeline=self.timeline, orders=self.orders))

    def test_cross_scene_order_and_reversed_citations(self):
        before = deepcopy(self.memory)
        self.assertEqual(list(evidence_timeline(self.memory)), ["160.1", "334.1"])
        self.assertEqual(self.memory, before)
        self.assertEqual(list(citation_index(self.memory, "in which the bouquet of red roses appeared")),
                         ["160.1", "334.1"])
        obj = dict(sightings=self.sightings, answer="A")
        with self.assertRaisesRegex(ValueError, "contradicts"):
            checked_temporal_answer(obj, self.timeline, self.orders)
        p = self.parser()
        self.assertFalse(p.accept(compact_json(obj)))
        obj["answer"] = "C"
        for char in compact_json(obj):
            self.assertTrue(p.accept(char))
        self.assertEqual(p.mode, "done")
        out = checked_temporal_answer(obj, self.timeline, self.orders)
        self.assertEqual(out["allowed_answers"], ["C", "D"])
        self.assertEqual([r["start_frame"] for r in out["sightings"]], [160, 334])

    def test_missing_ambiguous_and_unmapped(self):
        for rows in ([], self.sightings[:1], [dict(self.sightings[1], place="unmapped"), self.sightings[0]]):
            obj = dict(sightings=rows, answer="B")
            self.assertTrue(self.parser().accept(compact_json(obj)))
            out = checked_temporal_answer(obj, self.timeline, self.orders)
            self.assertEqual(out["allowed_answers"], list("ABCD"))
        self.timeline.clear()
        self.assertTrue(self.parser().accept('{"sightings":[],"answer":"D"}'))

    def test_ties_overlaps_and_returns(self):
        self.timeline["334.1"][0:2] = [160, 160]
        self.assertEqual(allowed_answers(order_costs(self.sightings, self.timeline, self.orders)), list("ABCD"))
        self.timeline["334.1"][0:2] = [100, 201]
        self.assertEqual(allowed_answers(order_costs(self.sightings, self.timeline, self.orders)), list("ABCD"))
        self.timeline["334.1"][0:2] = [334, 334]
        self.timeline["560.1"] = [560, 560, "Kitchen", "roses", "on Sink"]
        rows = [dict(evidence_id="560.1", place="Sink"), *self.sightings]
        self.assertEqual(allowed_answers(order_costs(rows, self.timeline, self.orders)), ["C", "D"])

    def test_fabricated_dates_or_places_and_duplicates_rejected(self):
        for bad in [dict(evidence_id="333.1", place="Table"), dict(evidence_id="160.1", place="Desk"),
                    dict(evidence_id="334.1", place="Sink"), dict(evidence_id="160.1", place="Table")]:
            obj = dict(sightings=[self.sightings[0], bad], answer="A")
            self.assertFalse(self.parser().accept(compact_json(obj)))

    def test_every_option_conflicts(self):
        self.timeline.update({"400.1": [400, 400, "", "", ""], "500.1": [500, 500, "", "", ""]})
        rows = self.sightings + [dict(evidence_id="400.1", place="Bin"),
                                 dict(evidence_id="500.1", place="Stove")]
        costs = order_costs(rows, self.timeline, self.orders)
        self.assertGreater(min(costs.values()), 0)
        self.assertEqual(allowed_answers(costs), ["A"])
