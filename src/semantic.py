import hashlib
import os

import numpy as np

from src.preprocessing import preprocess
import pandas as pd

from src.bm25 import BM25Retriever
from src.indexing import InvertedIndex
from src.tfidf import TfidfRetriever

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_NAME = "intfloat/multilingual-e5-base"
MAX_WORDS = 180
RRF_K = 60


def split_chunks(text: str, max_words: int = MAX_WORDS) -> list:
    chunks, buf = [], []
    for para in str(text).split("\n"):
        words = para.split()
        if buf and len(buf) + len(words) > max_words:
            chunks.append(" ".join(buf))
            buf = []
        buf.extend(words)
        while len(buf) > max_words:
            chunks.append(" ".join(buf[:max_words]))
            buf = buf[max_words:]
    if buf:
        chunks.append(" ".join(buf))
    return chunks


class SemanticEngine:
    def __init__(self, model_name: str = MODEL_NAME, model=None):
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name)
        self.model, self.model_name = model, model_name
        self.docs = pd.read_csv(os.path.join(ROOT, "data", "dataset_preprocessed.csv")).set_index("doc_id")
        self.index = InvertedIndex.load(os.path.join(ROOT, "data", "inverted_index.json"))
        self.bm25 = BM25Retriever(self.index)
        self.tfidf = TfidfRetriever(self.index)
        self.chunk_doc, self.chunks, passages = [], [], []
        for doc_id, row in self.docs.iterrows():
            for chunk in split_chunks(row["content_clean"]):
                self.chunk_doc.append(doc_id)
                self.chunks.append(chunk)
                passages.append(f"passage: {row['title']}. {chunk}")
        self.emb = self._load_or_encode(passages)

    def _encode(self, texts: list) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True,
                                            batch_size=16, show_progress_bar=len(texts) > 1))

    def _load_or_encode(self, passages: list) -> np.ndarray:
        key = hashlib.md5((self.model_name + "".join(passages)).encode()).hexdigest()
        path = os.path.join(ROOT, "data", f"embeddings_{key[:10]}.npy")
        if os.path.exists(path):
            return np.load(path)
        emb = self._encode(passages)
        np.save(path, emb)
        return emb

    def semantic(self, query: str, k: int = None) -> list:
        sims = self.emb @ self._encode([f"query: {query}"])[0]
        seen = {}
        for i in np.argsort(-sims, kind="stable"):
            seen.setdefault(self.chunk_doc[i], (float(sims[i]), self.chunks[i]))
        ranked = [(d, s, c) for d, (s, c) in seen.items()]
        return ranked[:k] if k else ranked

    def classic_ranking(self, query: str, method: str = "bm25") -> list:
        retriever = self.bm25 if method == "bm25" else self.tfidf
        return retriever.search(preprocess(query), k=self.index.N)

    def hybrid(self, query: str, k: int = None, rrf_k: int = RRF_K) -> list:
        scores = {}
        for ranking in (self.classic_ranking(query), self.semantic(query)):
            for rank, item in enumerate(ranking, start=1):
                scores[item[0]] = scores.get(item[0], 0.0) + 1.0 / (rrf_k + rank)
        ranked = sorted(scores.items(), key=lambda x: (-x[1], int(x[0][1:])))
        return ranked[:k] if k else ranked
