import pytest

from src.mocks import MockGenerativeModel
from src.pipeline import RagPipeline
from src.query_expander import QueryExpander


CORPUS = """\
Horizontal autoscaling adds new server instances when CPU or latency cross a threshold for a sustained window.

Load balancers spread incoming requests across backend instances using round-robin or least-connections.

A read-through cache like Redis absorbs traffic spikes by serving hot keys before they hit the database.

A message queue such as Kafka buffers bursts of requests so consumers downstream process at a steady rate.

Circuit breakers stop calling a failing downstream until it has time to recover, preventing cascading failures.
"""


@pytest.fixture(scope="module")
def pipeline():
    gen = MockGenerativeModel()
    expander = QueryExpander(generate_fn=lambda p: gen.generate_content(p).text)
    p = RagPipeline(query_expander=expander)
    p.ingest_text(CORPUS)
    return p


def test_ingestion_counts_paragraphs_correctly(pipeline):
    assert len(pipeline.store) == 5


def test_raw_retrieval_returns_top_k_and_sorted_scores(pipeline):
    res = pipeline.retrieve_raw("how do we handle peak load?", top_k=3)
    assert len(res) == 3
    assert all("doc" in r and "score" in r and "meta" in r for r in res)
    scores = [r["score"] for r in res]
    assert scores == sorted(scores, reverse=True)


def test_expanded_retrieval_runs_query_through_the_mock(pipeline):
    expanded, res = pipeline.retrieve_expanded("peak load handling", top_k=3)
    assert "autoscaling" in expanded.lower()
    assert len(res) == 3


def test_compare_packs_both_strategies_into_one_dict(pipeline):
    out = pipeline.compare("how does the system handle peak load?", top_k=3)
    assert out["query"].startswith("how")
    assert isinstance(out["expanded_query"], str)
    assert len(out["strategy_a"]) == 3
    assert len(out["strategy_b"]) == 3


def test_pipeline_without_expander_raises_on_expanded_retrieval():
    p = RagPipeline()
    p.ingest_text(CORPUS)
    with pytest.raises(ValueError):
        p.retrieve_expanded("anything", top_k=2)


def test_pipeline_without_expander_still_returns_strategy_a():
    p = RagPipeline()
    p.ingest_text(CORPUS)
    out = p.compare("peak load", top_k=2)
    assert out["strategy_a"] is not None
    assert out["strategy_b"] is None
