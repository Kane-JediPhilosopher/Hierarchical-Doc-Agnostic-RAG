from hierarchical_rag.local_embeddings import HashEmbeddings


def test_hash_embeddings_are_deterministic_and_normalized():
    embeddings = HashEmbeddings()
    first = embeddings.embed_query("mental health policy")
    second = embeddings.embed_query("mental health policy")

    assert first == second
    assert abs(sum(value * value for value in first) - 1.0) < 1e-9
