from __future__ import annotations

from typing import Any

import numpy as np


class VectorStore:
    """In-memory flat store. Numpy matmul for search.

    Vectors are assumed unit-normalized on the way in; we don't re-check
    on every search. Dot product == cosine similarity in that case.
    """

    def __init__(self, dim: int):
        self.dim = dim
        self._vecs = np.empty((0, dim), dtype=np.float32)
        self._docs: list[str] = []
        self._meta: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self._docs)

    def add(self, vectors: np.ndarray, docs: list[str], metadatas: list[dict] | None = None) -> None:
        if metadatas is None:
            metadatas = [{} for _ in docs]

        if not (vectors.shape[0] == len(docs) == len(metadatas)):
            raise ValueError(
                f"length mismatch: vectors={vectors.shape[0]}, "
                f"docs={len(docs)}, meta={len(metadatas)}"
            )
        if vectors.shape[1] != self.dim:
            raise ValueError(f"dim mismatch: expected {self.dim}, got {vectors.shape[1]}")

        self._vecs = np.vstack([self._vecs, vectors.astype(np.float32)])
        self._docs.extend(docs)
        self._meta.extend(metadatas)

    def search(self, query_vec: np.ndarray, top_k: int = 3) -> list[dict]:
        if len(self._docs) == 0:
            return []

        if query_vec.ndim == 1:
            query_vec = query_vec[None, :]
        if query_vec.shape[1] != self.dim:
            raise ValueError(f"query dim mismatch: expected {self.dim}, got {query_vec.shape[1]}")

        sims = (self._vecs @ query_vec.T).squeeze(-1)
        order = np.argsort(-sims)[:top_k]

        return [
            {"doc": self._docs[i], "score": float(sims[i]), "meta": self._meta[i]}
            for i in order
        ]
