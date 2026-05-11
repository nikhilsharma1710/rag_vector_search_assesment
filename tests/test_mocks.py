from src.mocks import MockGenerativeModel, MockTextEmbeddingModel, _MockResponse


def test_generative_model_matches_peak_load_canned_expansion():
    m = MockGenerativeModel()
    out = m.generate_content("rewrite this: peak load handling please").text
    assert "autoscaling" in out.lower()
    assert "load balancer" in out.lower()


def test_generative_model_matches_cascading_canned_expansion():
    m = MockGenerativeModel()
    out = m.generate_content("how to prevent cascading failures?").text
    assert "circuit breaker" in out.lower()
    assert "bulkhead" in out.lower()


def test_generative_model_matches_latency_canned_expansion():
    m = MockGenerativeModel()
    out = m.generate_content("ways to reduce latency").text
    assert "cdn" in out.lower() or "cache" in out.lower()


def test_generative_model_fallback_echoes_last_line():
    m = MockGenerativeModel()
    out = m.generate_content("preamble\nmore preamble\nthe actual unmatched query").text
    assert out == "the actual unmatched query"


def test_generative_model_response_has_text_attr():
    m = MockGenerativeModel()
    resp = m.generate_content("anything")
    assert isinstance(resp, _MockResponse)
    assert isinstance(resp.text, str)


def test_embedding_model_facade_returns_objects_with_values_attr():
    m = MockTextEmbeddingModel.from_pretrained("textembedding-gecko@003")
    out = m.get_embeddings(["hello world", "another"])
    assert len(out) == 2
    assert hasattr(out[0], "values")
    assert isinstance(out[0].values, list)
    assert len(out[0].values) == 384
