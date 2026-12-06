"""In-memory BM25 and exact identifier lookup for a pinned generation."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from math import log1p
from re import compile

from codeqa.domain import SearchHit, Unit

_WORD = compile(r"\w+")
_QUALIFIED_WORD = compile(r"\w+(?:\.\w+)*")
_CAMEL_BREAK = compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def identifier_tokens(text: str) -> tuple[str, ...]:
    """Extract whole query tokens before splitting identifiers into lexical terms."""
    tokens = (
        token.casefold()
        for word in _QUALIFIED_WORD.findall(text)
        for token in (word, *word.split("."))
    )
    return tuple(dict.fromkeys(tokens))


def _terms(text: str) -> Iterator[str]:
    for word in _WORD.findall(text):
        raw = word.casefold()
        yield raw
        parts = (part.casefold() for chunk in word.split("_") for part in _CAMEL_BREAK.split(chunk))
        yield from (part for part in parts if part and part != raw)


class LexicalIndex:
    def __init__(self, documents: Iterable[tuple[Unit, Sequence[str]]]) -> None:
        self.units: dict[str, Unit] = {}
        self.lengths: dict[str, int] = {}
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        self.identifiers: dict[str, set[str]] = defaultdict(set)
        for unit, identifiers in documents:
            uid = unit.id
            self.units[uid] = unit
            text = "\n".join(
                (unit.path, unit.qualname, unit.signature, unit.docstring or "", unit.code)
            )
            counts = Counter(_terms(text))
            self.lengths[uid] = counts.total()
            for term, count in counts.items():
                self.postings[term][uid] = count
            for identifier in identifiers:
                self.identifiers[identifier.casefold()].add(uid)
        self.average_length = sum(self.lengths.values()) / max(1, len(self.lengths))

    def search(self, query: str, limit: int) -> tuple[SearchHit, ...]:
        scores: dict[str, float] = defaultdict(float)
        k1, b = 1.2, 0.75
        for term in dict.fromkeys(_terms(query)):
            occurrences = self.postings.get(term)
            if not occurrences:
                continue
            idf = log1p((len(self.units) - len(occurrences) + 0.5) / (len(occurrences) + 0.5))
            for uid, frequency in occurrences.items():
                normalization = k1 * (1 - b + b * self.lengths[uid] / self.average_length)
                scores[uid] += idf * frequency * (k1 + 1) / (frequency + normalization)

        ranked = sorted(scores, key=lambda uid: (-scores[uid], uid))[:limit]
        return tuple(SearchHit(self.units[uid], scores[uid], ("lexical",)) for uid in ranked)

    def exact(self, identifiers: Sequence[str], limit: int) -> tuple[SearchHit, ...]:
        scores: Counter[str] = Counter()
        for identifier in dict.fromkeys(name.casefold() for name in identifiers):
            scores.update(self.identifiers.get(identifier, ()))
        ranked = sorted(scores, key=lambda uid: (-scores[uid], uid))[:limit]
        return tuple(
            SearchHit(self.units[uid], float(scores[uid]), ("identifier",)) for uid in ranked
        )
