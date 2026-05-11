import numpy as np
import pytest

from src.vector_store import VectorStore


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_search_returns_closest_first():
    store = VectorStore(dim=3)
    vecs = np.stack([_unit([1, 0, 0]), _unit([0, 1, 0]), _unit([0, 0, 1])])
    store.add(vecs, ["x", "y", "z"])

    res = store.search(_unit([0.9, 0.1, 0]), top_k=2)
    assert [r["doc"] for r in res] == ["x", "y"]
    # cosine sim with unit x-axis should be close to 1
    assert res[0]["score"] > 0.95


def test_top_k_is_respected():
    store = VectorStore(dim=3)
    vecs = np.stack([_unit([1, 0, 0]), _unit([0, 1, 0]), _unit([0, 0, 1])])
    store.add(vecs, ["a", "b", "c"])

    assert len(store.search(_unit([1, 0, 0]), top_k=1)) == 1
    assert len(store.search(_unit([1, 0, 0]), top_k=3)) == 3


def test_search_results_are_sorted_descending():
    rng = np.random.default_rng(42)
    raw = rng.standard_normal((10, 4)).astype(np.float32)
    vecs = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    store = VectorStore(dim=4)
    store.add(vecs, [f"doc{i}" for i in range(10)])

    q = _unit([0.3, 0.5, -0.2, 0.1])
    res = store.search(q, top_k=10)
    scores = [r["score"] for r in res]
    assert scores == sorted(scores, reverse=True)


def test_empty_store_returns_empty_list():
    store = VectorStore(dim=4)
    assert store.search(_unit([1, 2, 3, 4]), top_k=5) == []


def test_dimension_mismatch_on_add_raises():
    store = VectorStore(dim=3)
    with pytest.raises(ValueError, match="dim mismatch"):
        store.add(np.zeros((1, 5), dtype=np.float32), ["bad"])


def test_length_mismatch_on_add_raises():
    store = VectorStore(dim=3)
    with pytest.raises(ValueError, match="length mismatch"):
        store.add(np.zeros((2, 3), dtype=np.float32), ["only one"])


def test_metadata_round_trips():
    store = VectorStore(dim=2)
    store.add(
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        ["a", "b"],
        [{"chunk_id": 0, "source": "x"}, {"chunk_id": 1, "source": "y"}],
    )
    res = store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=1)
    assert res[0]["meta"] == {"chunk_id": 0, "source": "x"}
