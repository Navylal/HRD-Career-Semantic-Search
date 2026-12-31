import json
import math


def doc_num(doc_id: str) -> int:
    return int(doc_id[1:])


class InvertedIndex:
    def __init__(self):
        self.terms = {}
        self.doc_len = {}
        self.doc_ids = []

    def build(self, docs: dict) -> "InvertedIndex":
        self.doc_ids = sorted(docs, key=doc_num)
        for doc_id in self.doc_ids:
            tokens = docs[doc_id]
            self.doc_len[doc_id] = len(tokens)
            tf = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            for t, f in tf.items():
                entry = self.terms.setdefault(t, {"df": 0, "postings": {}})
                entry["postings"][doc_id] = f
                entry["df"] += 1
        self.terms = dict(sorted(self.terms.items()))
        return self

    @property
    def N(self) -> int:
        return len(self.doc_ids)

    @property
    def avgdl(self) -> float:
        return sum(self.doc_len.values()) / max(self.N, 1)

    def df(self, term: str) -> int:
        return self.terms.get(term, {}).get("df", 0)

    def tf(self, term: str, doc_id: str) -> int:
        return self.terms.get(term, {}).get("postings", {}).get(doc_id, 0)

    def postings(self, term: str) -> list:
        p = self.terms.get(term, {}).get("postings", {})
        return sorted(p, key=doc_num)

    def save(self, path: str) -> None:
        data = {
            "meta": {"N": self.N, "avgdl": round(self.avgdl, 4), "vocab_size": len(self.terms)},
            "doc_len": self.doc_len,
            "terms": {
                t: {"df": e["df"],
                    "postings": {d: e["postings"][d] for d in sorted(e["postings"], key=doc_num)}}
                for t, e in self.terms.items()
            },
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "InvertedIndex":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        idx = cls()
        idx.terms = data["terms"]
        idx.doc_len = data["doc_len"]
        idx.doc_ids = sorted(idx.doc_len, key=doc_num)
        return idx

    def show_term(self, term: str, max_docs: int = 8) -> str:
        e = self.terms.get(term)
        if not e:
            return f"{term} -> (tidak ada di index)"
        ids = self.postings(term)
        shown = ", ".join(f"{d}(tf={e['postings'][d]})" for d in ids[:max_docs])
        more = f", ... (+{len(ids) - max_docs} dokumen)" if len(ids) > max_docs else ""
        return f"{term} | df={e['df']} | idf~{math.log((self.N + 1) / (e['df'] + 1)) + 1:.3f} -> [{shown}{more}]"
