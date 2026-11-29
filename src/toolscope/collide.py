"""Stage 3 — Collide: embed every description and flag near-duplicate pairs across servers.

Embedders:
* ``sentence-transformers/<model>`` (``pip install toolscope[embed]``; FAISS used when present)
* ``tfidf`` — dependency-free fallback, fine for CI
* ``auto`` — sentence-transformers if installed, else TF-IDF

Cosine scales differ between embedders, so each has its own default "at risk" threshold.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .models import Catalog, Tool
from .text import split_identifier, stem, tokens

DEFAULT_ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_THRESHOLDS = {"tfidf": 0.30, "sentence-transformers": 0.70}


def tool_text(t: Tool) -> str:
    return f"{' '.join(split_identifier(t.name))}. {t.description}"


class TfidfEmbedder:
    name = "tfidf"

    def embed(self, texts: list[str]) -> np.ndarray:
        docs = [tokens(x) + [stem(w) for w in split_identifier(x.split(".")[0])] for x in texts]
        vocab = sorted({w for d in docs for w in d})
        index = {w: i for i, w in enumerate(vocab)}
        df = Counter(w for d in docs for w in set(d))
        n = len(docs)
        m = np.zeros((n, len(vocab)), dtype=np.float32)
        for r, d in enumerate(docs):
            for w, c in Counter(d).items():
                m[r, index[w]] = (1 + math.log(c)) * (math.log((1 + n) / (1 + df[w])) + 1)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)


class STEmbedder:
    name = "sentence-transformers"

    def __init__(self, model: str = DEFAULT_ST_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model_name = model
        self.model = SentenceTransformer(model)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def get_embedder(spec: str = "auto"):
    if spec == "tfidf":
        return TfidfEmbedder()
    if spec.startswith("sentence-transformers"):
        model = spec if "/" in spec else DEFAULT_ST_MODEL
        return STEmbedder(model)
    try:
        return STEmbedder()
    except Exception:  # noqa: BLE001 — not installed or model not downloadable
        return TfidfEmbedder()


@dataclass
class Pair:
    a: str
    b: str
    similarity: float
    cross_server: bool
    at_risk: bool


@dataclass
class CollideResult:
    embedder: str
    threshold: float
    ids: list[str]
    sim: np.ndarray  # full cosine matrix, rows/cols ordered like ids
    pairs: list[Pair]  # every unordered pair, highest similarity first

    @property
    def at_risk(self) -> list[Pair]:
        return [p for p in self.pairs if p.at_risk]

    def similarity(self, a: str, b: str) -> float:
        i, j = self.ids.index(a), self.ids.index(b)
        return float(self.sim[i, j])

    def neighbours(self, threshold: float | None = None, top: int = 3) -> dict[str, set[str]]:
        """Each tool's most similar tools (top-n, or everything over ``threshold``)."""
        th = self.threshold if threshold is None else threshold
        out: dict[str, set[str]] = {}
        for i, tid in enumerate(self.ids):
            order = np.argsort(-self.sim[i])
            near = [self.ids[j] for j in order if j != i][:top]
            over = {self.ids[j] for j in range(len(self.ids)) if j != i and self.sim[i, j] >= th}
            out[tid] = set(near) | over
        return out


def _knn(emb: np.ndarray) -> np.ndarray:
    """Full cosine matrix; FAISS when available (exact inner-product index), numpy otherwise."""
    try:
        import faiss

        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        d, i = index.search(emb, emb.shape[0])
        sim = np.zeros((emb.shape[0], emb.shape[0]), dtype=np.float32)
        rows = np.arange(emb.shape[0])[:, None]
        sim[rows, i] = d
        return sim
    except ImportError:
        return emb @ emb.T


def collide(catalog: Catalog, embedder=None, threshold: float | None = None, cross_server_only: bool = True) -> CollideResult:
    embedder = embedder or get_embedder("auto")
    tools = sorted(catalog.tools, key=lambda t: t.id)
    ids = [t.id for t in tools]
    emb = embedder.embed([tool_text(t) for t in tools])
    sim = _knn(emb)
    th = threshold if threshold is not None else DEFAULT_THRESHOLDS[embedder.name]
    pairs: list[Pair] = []
    for i in range(len(tools)):
        for j in range(i + 1, len(tools)):
            cross = tools[i].server != tools[j].server
            s = float(sim[i, j])
            pairs.append(Pair(ids[i], ids[j], round(s, 4), cross, s >= th and (cross or not cross_server_only)))
    pairs.sort(key=lambda p: -p.similarity)
    return CollideResult(embedder.name, th, ids, sim, pairs)
