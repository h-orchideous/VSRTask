"""Evidence selection by text and time from frozen V6 scenes. No access to labels or media."""

from collections import Counter, defaultdict
from math import log
import re
import unicodedata

STOP = set(
    """a an and are as at be by can did do does for from had has have he her his how i in into is
it its of on or she that the their there they this to was were what when where which who will with you
video picture screen image scene visible appears appeared show shows shown""".split()
)


def words(text):
    text = unicodedata.normalize("NFKC", text).lower().replace("grey", "gray")
    return re.findall(r"[^\W_]+", text)


def phrases(tokens, n):
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def features(text):
    tokens = [w for w in words(text) if w not in STOP]
    return set(phrases(tokens, 1) + phrases(tokens, 2))


class Index:
    def __init__(self, memory):
        self.views = list(memory["scenes"].values())
        self.visual = [features(v["fact"]) for v in self.views]
        count = Counter(w for doc in self.visual for w in doc)
        self.weights = {
            w: log(1 + (len(self.views) - n + 0.5) / (n + 0.5))
            for w, n in count.items()
        }
        self.speech = defaultdict(set)
        for i, v in enumerate(self.views):
            for cue in v["subtitles"]:
                tokens = words(cue["text"])
                for size in (3, 4, 5, 6):
                    for phrase in phrases(tokens, size):
                        self.speech[phrase].add(i)

    def locate(self, text):
        """Find distinctive contiguous shared phrases, including quotes embedded in prose."""
        tokens = words(text)
        for n in (6, 5, 4, 3):
            counts = Counter(
                i for p in phrases(tokens, n) for i in self.speech.get(p, ())
            )
            if counts and (n >= 4 or len(counts) == 1):
                return sorted(
                    i for i, c in counts.items() if c == max(counts.values())
                )[:4]
        return []

    def rank(self, text, n):
        terms = features(text)
        scores = [
            sum(self.weights[w] for w in sorted(terms & doc))
            / (0.65 + 0.35 * len(doc) / 100)
            for doc in self.visual
        ]
        return sorted((i for i, s in enumerate(scores) if s), key=lambda i: -scores[i])[
            :n
        ]

    def select(self, question, candidates):
        hits = self.locate(question)
        choices = [self.locate(c) for c in candidates]
        selected = set()

        def around(centers, left, right):
            for i in centers:
                selected.update(
                    range(max(0, i - left), min(len(self.views), i + right + 1))
                )

        if sum(map(bool, choices)) >= max(2, len(candidates) - 1):
            method = "option_quotes"
            for centers in choices:
                around(centers[:2], 1, 1)
            around(self.rank(question, 3), 0, 0)
        elif hits:
            method = "quote"
            around(hits, 3, 4)
        else:
            method = "visual"
            around(self.rank(question, 6), 1, 1)
            if "first" in question.lower():
                around([0], 0, 2)
            for c in candidates:
                around(self.rank(c, 2), 0, 0)
        if not selected:
            selected.update(range(0, len(self.views), max(1, len(self.views) // 12)))
        return method, sorted(selected)

    def render(self, indices):
        result = []
        for i in indices:
            v = self.views[i]
            visual = v["fact"] + (" [incomplete excerpt]" if v["at_limit"] else "")
            result.append(f"{v['frame']}-{v['end_frame']}s: {visual}")
            for cue in v["subtitles"]:
                result.append(
                    f"  {cue['start_s']:.1f}-{cue['end_s']:.1f}s speech: {cue['text']}"
                )
        return "\n".join(result).replace("<|", "< |")
