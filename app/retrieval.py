import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Method = Literal["bm25", "overlap"]
WORD = re.compile(r"[^\W_]+", re.UNICODE)
STOPWORDS = set("""
a about an and any are as at be been by can could do does for from get had has have
how i if in is it me my of on or our so the their them there these they this to up
us was we were what when where which who will with would you your
""".split())


def tokenize(text: str) -> list[str]:
    return [word for word in WORD.findall(text.casefold()) if word not in STOPWORDS]


def slug(text: str) -> str:
    return "-".join(WORD.findall(text.casefold()))


@dataclass(frozen=True)
class Passage:
    id: str
    document: str
    heading: str
    text: str


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float
    terms: tuple[str, ...]


def load_handbook(directory: Path) -> tuple[Passage, ...]:
    passages = []
    for path in sorted(directory.glob("*.md")):
        document, *sections = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)
        for section in sections:
            heading, _, body = section.partition("\n")
            if body.strip():
                passages.append(Passage(
                    id=f"{path.stem}/{slug(heading)}",
                    document=document.removeprefix("# ").strip(),
                    heading=heading.strip(),
                    text=body.strip(),
                ))
    if not passages or len({passage.id for passage in passages}) != len(passages):
        raise ValueError("The handbook must have passages with unique IDs.")
    return tuple(passages)


class SearchIndex:
    def __init__(self, passages: tuple[Passage, ...]):
        self.passages = passages
        self.counts = [Counter(tokenize(f"{p.heading} {p.text}")) for p in passages]
        self.lengths = [counts.total() for counts in self.counts]
        self.average_length = sum(self.lengths) / len(passages)
        frequency = Counter(term for counts in self.counts for term in counts)
        self.idf = {
            term: math.log1p((len(passages) - count + 0.5) / (count + 0.5))
            for term, count in frequency.items()
        }

    def search(self, question: str, method: Method, k: int = 3) -> list[Hit]:
        terms = set(tokenize(question))
        hits = []
        for passage, counts, length in zip(self.passages, self.counts, self.lengths):
            matches = tuple(sorted(terms & counts.keys()))
            if not matches:
                continue
            score = float(len(matches))
            if method == "bm25":
                # k1 controls term-frequency saturation and b normalizes passage length.
                k1, b = 1.2, 0.75
                normalization = k1 * (1 - b + b * length / self.average_length)
                score = sum(
                    self.idf[term] * counts[term] * (k1 + 1) / (counts[term] + normalization)
                    for term in matches
                )
            hits.append(Hit(passage, score, matches))
        return sorted(hits, key=lambda hit: (-hit.score, hit.passage.id))[:k]

    def has_evidence(self, question: str, hit: Hit) -> bool:
        # A transparent lexical heuristic. Unknown terms count against coverage.
        terms = set(tokenize(question))
        if len(terms) == 1:
            return self.idf[hit.terms[0]] >= 1.0
        return len(hit.terms) >= 2 and len(hit.terms) / len(terms) >= 0.34
