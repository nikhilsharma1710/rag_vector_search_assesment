import numpy as np
import pytest

from src.embedder import Embedder


# scope=module so the model only loads once for the whole file
@pytest.fixture(scope="module")
def emb():
    return Embedder()


def test_encode_returns_correct_shape(emb):
    out = emb.encode(["one sentence", "another sentence"])
    assert out.shape == (2, emb.dim)
    assert out.dtype == np.float32


def test_encode_accepts_single_string(emb):
    out = emb.encode("just one")
    assert out.shape == (1, emb.dim)


def test_vectors_are_l2_normalized_by_default(emb):
    out = emb.encode(["normalize me please"])
    norm = float(np.linalg.norm(out[0]))
    assert norm == pytest.approx(1.0, abs=1e-5)


def test_similar_sentences_score_higher_than_unrelated(emb):
    a, b, c = emb.encode([
        "the cat sat on the mat",
        "a feline rested on the rug",
        "kafka is a distributed log",
    ])
    cos_ab = float(np.dot(a, b))
    cos_ac = float(np.dot(a, c))
    assert cos_ab > cos_ac
