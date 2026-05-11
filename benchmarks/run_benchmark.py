# python -m benchmarks.run_benchmark

from __future__ import annotations

import json
from pathlib import Path

from src.mocks import MockGenerativeModel, MockTextEmbeddingModel
from src.pipeline import RagPipeline
from src.query_expander import QueryExpander


QUERIES = [
    "How does the system handle peak load?",
    "What prevents cascading failures between services?",
    "How can we reduce response latency for users?",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = REPO_ROOT / "data" / "corpus.txt"
REPORT_PATH = REPO_ROOT / "retrieval_benchmark.md"


def _truncate(text: str, n: int = 200) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _format_block(results) -> str:
    return "\n".join(
        f"{i}. (score={r['score']:.3f}) {_truncate(r['doc'])}"
        for i, r in enumerate(results, 1)
    )


def _build_markdown(comparisons, pipe) -> str:
    em = pipe.embedding_model
    out = [
        "# Retrieval Benchmark: Strategy A vs Strategy B",
        "",
        f"- Corpus size: {len(pipe.store)} chunks",
        f"- Embedding model: `{em.model_name}` "
        f"(mocked; locally backed by `{em.underlying_model_name}`, {pipe.dim}-dim)",
        f"- Generative model for expansion: `MockGenerativeModel` "
        f"(stand-in for `vertexai.generative_models.GenerativeModel`)",
        f"- Similarity: cosine (dot product on L2-normalized vectors)",
        f"- Top-k: 3",
        "",
        "Strategy A is direct embedding search on the raw user query.",
        "Strategy B rewrites the query through a (mocked) `GenerativeModel` to",
        "expand it with synonyms and related technical terms before encoding.",
        "",
    ]

    for c in comparisons:
        out.append(f"## Query: {c['query']}")
        out.append("")
        out.append(f"**Expanded form (Strategy B):**  ")
        out.append(f"> {c['expanded_query']}")
        out.append("")
        out.append("**Strategy A - Raw vector search**")
        out.append("```")
        out.append(_format_block(c["strategy_a"]))
        out.append("```")
        out.append("**Strategy B - Query expansion + vector search**")
        out.append("```")
        out.append(_format_block(c["strategy_b"]))
        out.append("```")

        a_ids = {r["meta"].get("chunk_id") for r in c["strategy_a"]}
        b_ids = {r["meta"].get("chunk_id") for r in c["strategy_b"]}
        overlap = len(a_ids & b_ids)
        out.append(f"_Top-3 overlap: {overlap}/3._")
        out.append("")

    return "\n".join(out)


def main() -> None:
    # Vertex SDK is mocked end-to-end here: gecko for embeddings, gemini
    # for the expansion rewrite.
    embedding_model = MockTextEmbeddingModel.from_pretrained("textembedding-gecko@003")
    gen = MockGenerativeModel(model_name="gemini-1.5-pro")
    expander = QueryExpander(generate_fn=lambda p: gen.generate_content(p).text)

    pipe = RagPipeline(embedding_model=embedding_model, query_expander=expander)
    pipe.ingest_file(str(CORPUS_PATH))

    comparisons = [pipe.compare(q, top_k=3) for q in QUERIES]

    REPORT_PATH.write_text(_build_markdown(comparisons, pipe), encoding="utf-8")
    print(json.dumps(comparisons, indent=2, default=str))
    print(f"\nWrote {REPORT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
