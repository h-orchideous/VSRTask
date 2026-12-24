"""Time-aware evidence retrieval. Never access image files or question metadata."""

from collections import Counter
from difflib import SequenceMatcher
import re

from memory.v6_retrieval import Index, words, phrases


def clean_visual(row):
    """Use actual sampling boundaries as clock, removing copied time labels."""
    lo, hi = row["frame"], row["end_frame"]

    def keep(m):
        if lo <= int(m["first"]) <= int(m["last"] or m["first"]) <= hi:
            return m[0]
        return ""

    return re.sub(
        r"(?i)(?:\b(?:at|from|between)\s+)?\b(?P<first>\d{1,4})(?:s?\s*(?:–|-|to|and)\s*(?P<last>\d{1,4}))?s\b[:,]?\s*",
        keep,
        row["fact"],
    ).strip()


def quoted(text):
    return [
        s.strip()
        for s in re.findall(r'(?<!\w)["“‘\x27](.+?)["”’\x27](?!\w)', text)
        if len(words(s)) >= 3
    ]


def sequence_parts(text):
    return [
        part
        for part in re.split(r"(?i);|,\s*(?:then|finally|next)\b", text)
        if len(words(part)) > 2
    ]


class Focus(Index):
    def __init__(self, memory):
        super().__init__(
            {
                "scenes": {
                    k: dict(v, fact=clean_visual(v))
                    for k, v in memory["scenes"].items()
                }
            }
        )
        self.lines = [
            (i, words(c["text"]))
            for i, v in enumerate(self.views)
            for c in v["subtitles"]
        ]

    def align(self, phrase):
        target = words(phrase)
        n = min(3, len(target))
        if n < 2:
            return []
        needles = set(phrases(target, n))
        counts = Counter()
        for i, line in self.lines:
            common = len(needles.intersection(phrases(line, n)))
            if common and common / len(needles) >= 0.55:
                counts[i] = max(counts[i], common)
            elif common and len(target) >= 5 and abs(len(target) - len(line)) <= 2:
                # Preserve a distinctive quote even with a minor ASR or spelling difference.
                similarity = SequenceMatcher(
                    None, " ".join(target), " ".join(line)
                ).ratio()
                if similarity >= 0.88:
                    counts[i] = max(counts[i], similarity * len(needles))
        if not counts:
            return []
        return [i for i, c in counts.most_common(4) if c == max(counts.values())]

    def rank_unique(self, text, n):
        seen = set()
        for i in self.rank(text, len(self.views)):
            visual = self.views[i]["fact"]
            if visual not in seen:
                seen.add(visual)
                yield i
                if len(seen) >= n:
                    return

    def select(self, question, candidates):
        selected = set()

        def around(centers, left, right):
            for i in centers:
                selected.update(
                    range(max(0, i - left), min(len(self.views), i + right + 1))
                )

        options = [self.align(c) for c in candidates]
        anchors = [i for quote in quoted(question) for i in self.align(quote)]
        if (
            len({i for hits in options for i in hits}) >= 2
            and sum(bool(hits) for hits in options) >= 2
        ):
            method = "option_quotes"
            for hits in options:
                around(hits[:2], 1, 1)
            around(self.rank_unique(question, 3), 0, 0)
        elif anchors:
            method = "quote"
            question_words = set(words(question))
            around(
                anchors[:3],
                5 if "before" in question_words else 2,
                5 if "after" in question_words else 2,
            )
        elif any(len(sequence_parts(c)) >= 3 for c in candidates):
            method = "sequence"
            for c in candidates:
                for part in sequence_parts(c):
                    around(self.rank_unique(part, 2), 0, 0)
        else:
            method = "visual"
            around(self.rank_unique(question, 5), 1, 1)
            for c in candidates:
                around(self.rank_unique(question + " " + c, 1), 0, 0)
            if "first" in words(question):
                around([0], 0, 2)
        if not selected:
            return super().select(question, candidates)
        return method, sorted(selected)

    def render(self, indices):
        # Preserve every selected interval and quote, store the exact visual string once.
        lines = []
        first = {}
        for i in indices:
            row = self.views[i]
            text = row["fact"]
            if text in first:
                text = f"Same description as at {first[text]}s."
            else:
                first[text] = row["frame"]
                if row["at_limit"]:
                    text += " [excerpt ends]"
            lines.append(f"{row['frame']}-{row['end_frame']}s: {text}")
            lines.extend(
                f"  {c['start_s']:.1f}-{c['end_s']:.1f}s quote: {c['text']}"
                for c in row["subtitles"]
            )
        return "\n".join(lines).replace("<|", "< |")
