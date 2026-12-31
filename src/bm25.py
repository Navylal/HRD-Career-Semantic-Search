import math

from src.indexing import InvertedIndex


class BM25Retriever:
    def __init__(self, index: InvertedIndex, k1: float = 1.2, b: float = 0.75):
        self.index = index
        self.k1, self.b = k1, b
        N = index.N
        self.idf = {t: math.log(1 + (N - e["df"] + 0.5) / (e["df"] + 0.5))
                    for t, e in index.terms.items()}

    def tf_component(self, tf: float, dl: float) -> float:
        norm = self.k1 * (1 - self.b + self.b * dl / self.index.avgdl)
        return tf * (self.k1 + 1) / (tf + norm)

    def search(self, tokens: list, k: int = 10) -> list:
        terms = [t for t in dict.fromkeys(tokens) if t in self.idf]
        if not terms:
            return []
        scores = {}
        for t in terms:
            for d, tf in self.index.terms[t]["postings"].items():
                scores[d] = scores.get(d, 0.0) + self.idf[t] * self.tf_component(tf, self.index.doc_len[d])
        ranked = sorted(scores.items(), key=lambda x: (-x[1], int(x[0][1:])))
        return ranked[:k]

    def score_all(self, tokens: list) -> dict:
        return dict(self.search(tokens, k=self.index.N))

    def explain(self, tokens: list, doc_id: str) -> list:
        rows = []
        dl = self.index.doc_len[doc_id]
        for t in dict.fromkeys(tokens):
            if t not in self.idf:
                continue
            tf = self.index.tf(t, doc_id)
            rows.append({"term": t, "tf": tf, "df": self.index.df(t), "idf": self.idf[t],
                         "dl": dl, "tf_comp": self.tf_component(tf, dl) if tf else 0.0,
                         "skor": self.idf[t] * self.tf_component(tf, dl) if tf else 0.0})
        return rows
