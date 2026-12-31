import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def prf(ranked: list, relevant: set, k: int) -> tuple:
    hits = sum(1 for d in ranked[:k] if d in relevant)
    p = hits / k
    r = hits / len(relevant)
    f = 2 * p * r / (p + r) if hits else 0.0
    return p, r, f


def average_precision(ranked: list, relevant: set, k: int = 10) -> float:
    hits, total = 0, 0.0
    for i, d in enumerate(ranked[:k], start=1):
        if d in relevant:
            hits += 1
            total += hits / i
    return total / min(len(relevant), k)


def reciprocal_rank(ranked: list, relevant: set) -> float:
    for i, d in enumerate(ranked, start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def load_queries() -> pd.DataFrame:
    q = pd.read_csv(os.path.join(ROOT, "evaluation", "queries.csv"))
    q["relevant"] = q["relevant_docs"].map(lambda s: set(s.split(";")))
    return q
