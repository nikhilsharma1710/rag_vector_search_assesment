# Design notes

## Cosine vs euclidean

Cosine. Sentence-transformer models are angular-trained, so direction is
the signal and magnitude is basically noise. Cosine reads that off
directly.

Cosine also gives a bounded score in [-1, 1] independent of the model,
which is what you want if you're going to log it or threshold on it.
Euclidean works out to the same ranking on normalized vectors
(`||a-b||^2 = 2 - 2*cos(a,b)`), but the score isn't comparable across
runs the same way.

What i do in code: normalize on the way in, normalize on the way out,
then dot product. Same thing Vertex Matching Engine does by default
(`DOT_PRODUCT_DISTANCE` on normalized vectors), so this carries over.

## Moving to Vertex Matching Engine

The pipeline already calls embeddings through
`model.get_embeddings([...])` — that's the Vertex API surface, the mock
just happens to implement it. So step one is literally:

```python
from vertexai.language_models import TextEmbeddingModel
embedding_model = TextEmbeddingModel.from_pretrained("textembedding-gecko@003")
```

Same for the rewrite — `GenerativeModel("gemini-1.5-pro")` slots into
`QueryExpander`'s `generate_fn`. Prompt template stays in
`query_expander.py` so prompt changes go through review.

The actual index part is where work lives:

- Build a Matching Engine index from the embeddings. TreeAH below ~10M
  vectors. Distance: `DOT_PRODUCT_DISTANCE` on normalized inputs —
  matches what we do now so retrieval behavior shouldn't shift.
- Deploy to an `IndexEndpoint`. Public is fine for a smoke test, VPC
  peering (or PSC) for anything real.
- `VectorStore.search` becomes `MatchServiceClient.find_neighbors`. The
  shape going in (query vec, top_k) and coming out (neighbors with
  scores) is close enough that the pipeline barely changes.

A few things i'd watch:

- Vertex caps embedding requests at 250 inputs. Batch and cache to GCS or
  BQ, otherwise a re-index re-pays inference for no reason.
- `ingest_text` is synchronous right now — fine for 10 chunks, not for
  prod. That gets ripped out and turned into a Dataflow job that writes
  embeddings to the index out-of-band.
- The canned expansions in `MockGenerativeModel` are throwaway. Real
  gemini needs a length-bounded prompt + a sanity check on the output
  (which `QueryExpander.expand` already does — falls back to the raw
  query when the rewrite looks degenerate).
- Log `(query, expanded_query, top_k_ids, scores)` to BQ from day one.
  Without this you can't run recall@k / MRR later.
