"""Stand-ins for the Vertex AI SDK classes we touch.

- vertexai.generative_models.GenerativeModel  -> MockGenerativeModel
- vertexai.language_models.TextEmbeddingModel -> MockTextEmbeddingModel
"""

from __future__ import annotations


class _MockResponse:
    def __init__(self, text: str):
        self.text = text


class MockGenerativeModel:
    # canned expansions keyed off substrings in the prompt. real gemini is
    # non-deterministic; for a benchmark you want reproducibility.
    _CANNED = {
        "peak load": (
            "Techniques and infrastructure patterns for handling traffic spikes "
            "and sudden load, including horizontal autoscaling, load balancers, "
            "read-through caching with Redis, database read replicas, "
            "queue-based load leveling, rate limiting, and capacity planning "
            "for bursts."
        ),
        "cascading": (
            "Preventing cascading failures and fault propagation between "
            "microservices using circuit breakers, bulkheads, timeouts, "
            "retry budgets, and back-pressure to isolate failure domains."
        ),
        "latency": (
            "Reducing user-facing response latency through CDN edge caching of "
            "static assets, in-memory caches for hot keys, connection pooling "
            "for database and TCP reuse, and putting content closer to users."
        ),
    }

    def __init__(self, model_name: str = "gemini-1.5-pro"):
        self.model_name = model_name

    def generate_content(self, prompt: str) -> _MockResponse:
        lower = prompt.lower()
        for key, expansion in self._CANNED.items():
            if key in lower:
                return _MockResponse(expansion)
        # unmatched query: just echo the last non-empty line. ugly but stable.
        lines = [ln for ln in prompt.strip().splitlines() if ln.strip()]
        return _MockResponse(lines[-1] if lines else "")


class _EmbeddingValue:
    def __init__(self, values: list[float]):
        self.values = values


class MockTextEmbeddingModel:
    def __init__(self, embedder, model_name: str = "textembedding-gecko@003"):
        self._embedder = embedder
        self.model_name = model_name

    @classmethod
    def from_pretrained(cls, model_name: str) -> "MockTextEmbeddingModel":
        from .embedder import Embedder
        return cls(Embedder(), model_name=model_name)

    @property
    def underlying_model_name(self) -> str:
        return self._embedder.model_name

    def get_embeddings(self, texts: list[str]) -> list[_EmbeddingValue]:
        vecs = self._embedder.encode(texts)
        return [_EmbeddingValue(v.tolist()) for v in vecs]
