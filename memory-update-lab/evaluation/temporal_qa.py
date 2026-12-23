"""Chronological evidence for VSR order questions, derived only from frozen memory."""
from collections import Counter
import re

VSR_QA_PROMPT = """Which option is most likely given the frozen video memory?
Check every scene, including events and observations of other entities that mention the target.
The timeline highlights possible target mentions across scenes, sorted by absolute frame.
The full frozen memory is also available for context and aliases. An ID identifies
one record. Each value is [first frame, last frame, scene, subject, evidence]. A range is inclusive.
First extract dated observations of the target object. Review every timeline record for the
target as either subject or part of the evidence. Include every distinct supported location,
even if only a subset of the answer is known. Cite the earliest specific observation at each
location. Prefer exact frames over event intervals. Generic objects and empty landmarks are
insufficient. Use the record ID exactly. Match each sighting to an option location explicitly
named in the cited subject or evidence. Use "unmapped" for other locations. Do not discard
it. Never invent sightings. Keep separate instances distinct.
Compare the four options using earlier and later frames, regardless of scene or JSON order.
Do not assume an order within overlapping intervals. Missing evidence alone excludes no option.
Even with partial evidence, choose the most likely option A, B, C or D. Return JSON only."""

QA_FORMAT = """{"sightings":[{"evidence_id":"ID","place":"label or unmapped"}],"answer":"LETTER"}
Extract the target sightings from the timeline first. Use all available partial evidence."""


def option_orders(options):
    orders = {}
    for letter, text in zip("ABCD", options):
        label, sep, rest = text.partition(".")
        places = [part.strip() for part in rest.split(",")]
        if not sep or label.strip() != letter or not all(places) or len(set(places)) != len(places):
            raise ValueError("Expected labeled location permutations")
        orders[letter] = places
    if len(options) != 4 or any(set(row) != set(orders["A"]) for row in orders.values()):
        raise ValueError("Expected four permutations of the same locations")
    return orders


def evidence_timeline(memory):
    rows = []
    for scene, block in memory["scenes"].items():
        for name, entity in block["entities"].items():
            for obs in entity["observations"]:
                frame = obs["frame"]
                rows.append([frame, frame, scene, name, obs["relation"] + " " + obs["reference"]])
        for event in block["events"]:
            rows.append([event["start_frame"], event["end_frame"], scene, "event", event["event"]])
            for name, phase in event["phases"].items():
                rows.append([phase["start_frame"], phase["end_frame"], scene, name, phase["summary"]])
    for change in memory["change_log"]:
        frame = change["frame"]
        rows.append([frame, frame, "", "change", change["change"]])
    counts = Counter()
    timeline = {}
    for record in sorted(rows, key=lambda r: (r[0], r[1])):
        frame = record[0]
        counts[frame] += 1
        timeline[f"{frame}.{counts[frame]}"] = record
    return timeline


def citation_index(memory, question):
    """Highlight literal mentions for exact citations. QA still receives the entire memory."""
    timeline = evidence_timeline(memory)
    match = re.search(r"in which the (.+?) appeared", question, re.I)
    if not match:
        return timeline
    words = set(re.findall(r"[a-z0-9]+", match[1].casefold())) - {"a", "the", "of"}
    hits = {key: row for key, row in timeline.items()
            if words.intersection(re.findall(r"[a-z0-9]+", " ".join(row[3:]).casefold()))}
    return hits or timeline


def cited_places(record, places):
    """Only literal place labels may impose a hard order on the model's choice."""
    text = " ".join(record[3:]).replace("_", " ").casefold()
    return [p for p in places if re.search(r"(?<!\w)" + re.escape(p.casefold()) + r"(?!\w)", text)] + ["unmapped"]


def ordered_sightings(sightings, timeline):
    """Keep first cited appearance per place. A later return cannot reverse it."""
    first = {}
    for row in sightings:
        key = row["evidence_id"]
        start, end = timeline[key][:2]
        place = row["place"]
        if place == "unmapped":
            continue
        if place not in first or (start, end) < first[place][:2]:
            first[place] = (start, end, key)
    return [dict(place=place, evidence_id=key, start_frame=start, end_frame=end)
            for place, (start, end, key) in sorted(first.items(), key=lambda p: p[1])]


def order_costs(sightings, timeline, orders):
    """Count reversed disjoint evidence pairs. Ties and missing places carry no penalty."""
    rows = ordered_sightings(sightings, timeline)
    pairs = [(a["place"], b["place"]) for a in rows for b in rows if a["end_frame"] < b["start_frame"]]
    return {letter: sum(order.index(a) > order.index(b) for a, b in pairs)
            for letter, order in orders.items()}


def allowed_answers(costs):
    # If evidence conflicts with all four choices, preserve the model's choice
    # among the orders that contradict the fewest observed pairs.
    best = min(costs.values())
    return [k for k, cost in costs.items() if cost == best]


def checked_temporal_answer(reply, timeline, orders):
    sightings = reply["sightings"]
    for item in sightings:
        record = timeline.get(item["evidence_id"])
        if not record or item["place"] not in cited_places(record, orders["A"]):
            raise ValueError("Unsubstantiated time or location in citation")
    costs = order_costs(sightings, timeline, orders)
    allowed = allowed_answers(costs)
    if reply["answer"] not in allowed:
        raise ValueError("Answer contradicts the cited frame order")
    rows = ordered_sightings(sightings, timeline)
    for item in sightings:
        if item["place"] == "unmapped":
            first, last = timeline[item["evidence_id"]][:2]
            rows.append(dict(item, start_frame=first, end_frame=last))
    rows.sort(key=lambda r: (r["start_frame"], r["end_frame"]))
    facts = []
    for row in rows:
        start, end = row["start_frame"], row["end_frame"]
        date = str(start) if start == end else f"{start}-{end}"
        evidence = timeline[row["evidence_id"]]
        row["evidence"] = evidence[2:]
        label = row["place"] if row["place"] != "unmapped" else " ".join(evidence[3:])
        facts.append(f"{label} (frame {date})")
    reason = ", ".join(facts) or "No dated matches"
    if min(costs.values()):
        reason += ". Every option conflicts with some cited evidence."
    elif len(allowed) > 1:
        reason += ". Evidence leaves multiple options possible."
    return dict(answer=reply["answer"], reason=reason, sightings=rows,
                order_violations=costs, allowed_answers=allowed)
