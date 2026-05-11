from __future__ import annotations

from typing import Any

import numpy as np

from .mocks import MockTextEmbeddingModel
from .query_expander import QueryExpander
from .vector_store import VectorStore


DEFAULT_EMBEDDING_MODEL = "textembedding-gecko@003"


def _split_paragraphs(text: str) -> list[str]:
    # TODO: replace with a real chunker once the corpus stops being
    # already-paragraphed.
    chunks = [p.strip() for p in text.split("\n\n")]
    return [c for c in chunks if c]


def _to_unit_vectors(rows: list[list[float]]) -> np.ndarray:
    arr = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


class RagPipeline:
    def __init__(self, embedding_model=None, query_expander: QueryExpander | None = None):
        self.embedding_model = embedding_model or MockTextEmbeddingModel.from_pretrained(
            DEFAULT_EMBEDDING_MODEL
        )
        # one probe call to learn the dim. real vertex doesn't expose it
        # on the model, so this keeps both code paths the same.
        probe = self.embedding_model.get_embeddings(["probe"])[0].values
        self.dim = len(probe)
        self.store = VectorStore(dim=self.dim)
        self.expander = query_expander

    def _embed(self, texts) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        out = self.embedding_model.get_embeddings(texts)
        # normalize on our side. gecko returns unnormalized vectors in prod;
        # MiniLM happens to return normalized ones. Either way cosine works.
        return _to_unit_vectors([e.values for e in out])

    def ingest_text(self, text: str) -> int:
        chunks = _split_paragraphs(text)
        if not chunks:
            return 0
        vecs = self._embed(chunks)
        metas = [{"chunk_id": i} for i in range(len(chunks))]
        self.store.add(vecs, chunks, metas)
        return len(chunks)

    def ingest_file(self, path: str) -> int:
        with open(path, "r", encoding="utf-8") as f:
            return self.ingest_text(f.read())

    def retrieve_raw(self, query: str, top_k: int = 3) -> list[dict]:
        qv = self._embed(query)
        return self.store.search(qv, top_k=top_k)

    def retrieve_expanded(self, query: str, top_k: int = 3) -> tuple[str, list[dict]]:
        if self.expander is None:
            raise ValueError("query expander was not configured for this pipeline")
        expanded = self.expander.expand(query)
        qv = self._embed(expanded)
        return expanded, self.store.search(qv, top_k=top_k)

    def compare(self, query: str, top_k: int = 3) -> dict[str, Any]:
        raw = self.retrieve_raw(query, top_k=top_k)
        if self.expander is None:
            return {"query": query, "expanded_query": None, "strategy_a": raw, "strategy_b": None}
        expanded, exp = self.retrieve_expanded(query, top_k=top_k)
        return {
            "query": query,
            "expanded_query": expanded,
            "strategy_a": raw,
            "strategy_b": exp,
        }
