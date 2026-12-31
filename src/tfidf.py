import math
from collections import Counter

from src.indexing import InvertedIndex


class TfidfRetriever:
    def __init__(self, index: InvertedIndex):
        self.index = index
        N = index.N
        self.idf = {t: math.log((N + 1) / (e["df"] + 1)) + 1 for t, e in index.terms.items()}
        sq = {d: 0.0 for d in index.doc_ids}
        for t, e in index.terms.items():
            for d, tf in e["postings"].items():
                sq[d] += (self.tf_weight(tf) * self.idf[t]) ** 2
        self.doc_norm = {d: math.sqrt(v) for d, v in sq.items()}

    @staticmethod
    def tf_weight(tf: int) -> float:
        return 1.0 + math.log(tf) if tf > 0 else 0.0

    def query_vector(self, tokens: list) -> dict:
        counts = Counter(t for t in tokens if t in self.idf)
        return {t: self.tf_weight(c) * self.idf[t] for t, c in counts.items()}

    def doc_vector(self, doc_id: str) -> dict:
        return {t: self.tf_weight(e["postings"][doc_id]) * self.idf[t]
                for t, e in self.index.terms.items() if doc_id in e["postings"]}

    def search(self, tokens: list, k: int = 10) -> list:
        q = self.query_vector(tokens)
        if not q:
            return []
        q_norm = math.sqrt(sum(w * w for w in q.values()))
        dot = {}
        for t, wq in q.items():
            for d, tf in self.index.terms[t]["postings"].items():
                dot[d] = dot.get(d, 0.0) + wq * self.tf_weight(tf) * self.idf[t]
        scores = {d: s / (q_norm * self.doc_norm[d]) for d, s in dot.items()}
        ranked = sorted(scores.items(), key=lambda x: (-x[1], int(x[0][1:])))
        return ranked[:k]

    def score_all(self, tokens: list) -> dict:
        return dict(self.search(tokens, k=self.index.N))
