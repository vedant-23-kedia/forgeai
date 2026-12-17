"""BM25 retrieval with an idf-weighted coverage score.

BM25 on its own always returns *something*, even for a question about the moon landing.
So next to the BM25 score we also compute `coverage`: how much of the question's (idf weighted)
vocabulary actually shows up in the chunk. Words that never occur in the corpus count as
maximally informative, which is exactly what we want for out-of-scope questions.
"""
import math
from dataclasses import dataclass

from .docs import Chunk
from .util import tokens


@dataclass
class Hit:
    chunk: Chunk
    score: float
    coverage: float
    rank: int = 0


class BM25Index:
    def __init__(self, chunks: list, k1: float = 1.4, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.toks = [tokens(c.index_text) for c in chunks]
        self.tsets = [set(t) for t in self.toks]
        self.N = max(1, len(chunks))
        self.avgdl = sum(len(t) for t in self.toks) / self.N or 1.0
        df = {}
        for ts in self.tsets:
            for t in ts:
                df[t] = df.get(t, 0) + 1
        self.df = df
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.max_idf = math.log(1 + (self.N + 0.5) / 0.5)
        self.vocab = set(df)

    def idf_of(self, term: str) -> float:
        return self.idf.get(term, self.max_idf)

    def _scores(self, q_terms: list) -> list:
        out = []
        for i, toks in enumerate(self.toks):
            if not toks:
                out.append(0.0)
                continue
            tf = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            dl = len(toks)
            s = 0.0
            for t in q_terms:
                f = tf.get(t)
                if not f:
                    continue
                s += self.idf_of(t) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out

    def coverage(self, q_terms: list, idx: int) -> float:
        total = sum(self.idf_of(t) for t in q_terms)
        if total <= 0:
            return 0.0
        got = sum(self.idf_of(t) for t in q_terms if t in self.tsets[idx])
        return got / total

    def search(self, query: str, top_k: int = 5, extra_terms: str = "") -> list:
        # extra_terms (query expansion) help the ranking but are not counted in coverage,
        # otherwise expanding a query would make it look less supported
        base = list(dict.fromkeys(tokens(query)))
        q_terms = list(dict.fromkeys(base + tokens(extra_terms)))
        if not q_terms:
            return []
        scores = self._scores(q_terms)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        hits = []
        for rank, i in enumerate(order[:top_k], 1):
            if scores[i] <= 0:
                break
            hits.append(Hit(self.chunks[i], scores[i], self.coverage(base or q_terms, i), rank))
        return hits

    def full_ranking(self, query: str, extra_terms: str = "") -> list:
        q_terms = list(dict.fromkeys(tokens(query) + tokens(extra_terms)))
        scores = self._scores(q_terms) if q_terms else [0.0] * len(self.chunks)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self.chunks[i] for i in order]

    def unknown_terms(self, query: str) -> list:
        return [t for t in dict.fromkeys(tokens(query)) if t not in self.vocab and not t.isdigit()]
