# Local RAG benchmark

This is a small RAG pipeline that compares two retrieval strategies on a technical
corpus:

- **A** - raw vector search.
- **B** - same search, but the query is rewritten by a (mocked) generative
  model first.

Vertex AI is mocked end to end so this runs offline. See
[`docs/design.md`](docs/design.md) for the cosine-vs-euclidean note and
the Vertex Matching Engine migration plan.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

First run pulls the `all-MiniLM-L6-v2` weights (~80MB) into the HF cache.
After that it's all local.

## Run the benchmark

```bash
python -m benchmarks.run_benchmark
```

Writes `retrieval_benchmark.md` and prints the JSON to stdout.

## Run the tests

```bash
pytest
```

The embedder tests load the real model, so the first run pulls weights;
everything else is offline.

## Layout

```
src/
  embedder.py        sentence-transformers wrapper (internal)
  mocks.py           MockGenerativeModel + MockTextEmbeddingModel
  query_expander.py  rewrites a query via any generate_fn callable
  vector_store.py    numpy-backed flat store, cosine via dot product
  pipeline.py        ingestion + both retrieval strategies
data/corpus.txt      10 paragraphs on scaling and reliability
tests/               pytest suites
benchmarks/          the runnable comparison
docs/design.md       similarity metric + Vertex migration notes
```

## Notes

- Numpy for the store. 10 chunks isn't worth a FAISS dep on arm64.
- Cosine via dot product on L2-normalized vectors. This is also what
  Vertex Matching Engine uses by default (`DOT_PRODUCT_DISTANCE` on
  normalized inputs), so the local choice and the prod choice line up.
- The pipeline calls embeddings through the Vertex-shaped
  `TextEmbeddingModel.get_embeddings(...)` API. Locally this hits
  `MockTextEmbeddingModel`; swapping to real Vertex is a different
  `from_pretrained(...)` call.
- The mock's query expansions are canned per-query family so the
  benchmark is reproducible. The real Gemini is non-deterministic, which
  is fine in prod but unhelpful when reviewing a benchmark.

## Caveats

- B beats A on score, but rank-1 usually doesn't move. Small, clean
  corpus + clear queries = the easy questions are already easy. A noisier
  corpus is where this gets interesting.
- No relevance harness yet. "B is better than A" really wants labelled
  queries with recall@k / MRR. Noted in `docs/design.md` as the first
  follow-up.
