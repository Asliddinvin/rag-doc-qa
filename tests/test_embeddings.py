import numpy as np

from docqa.embeddings import HashingEmbedder


def test_vectors_are_normalised_and_deterministic():
    emb = HashingEmbedder(dim=128)
    a1, a2 = emb.embed(["Kutubxona soat 9 da ochiladi", "Kutubxona soat 9 da ochiladi"])
    assert len(a1) == 128
    assert np.isclose(np.linalg.norm(a1), 1.0)
    assert a1 == a2


def test_similar_texts_score_higher():
    emb = HashingEmbedder()
    q, near, far = emb.embed(
        ["how many books can I borrow", "you can borrow five books", "core hours are 10 to 16"]
    )
    assert np.dot(q, near) > np.dot(q, far)


def test_empty_text_gives_zero_vector():
    (vec,) = HashingEmbedder(dim=16).embed([""])
    assert vec == [0.0] * 16
