import json

from neural_link.config import Settings
from neural_link.indexer import VaultIndexer
from neural_link.search import lexical_scores, recall, search


def _index(vault, store, device="cpu"):
    VaultIndexer(vault, store, Settings(device=device)).run(full=True)


def test_search_finds_relevant_note(sample_vault, tmp_path):
    store = tmp_path / "store"
    _index(sample_vault, store)
    result = search(store, "cosine similarity dot product vectors", k=3, settings=Settings(device="cpu"))
    assert result["total_candidates"] == 17
    paths = [hit["path"] for hit in result["hits"]]
    assert "concepts/cosine-similarity.md" in paths
    top_hit = result["hits"][0]
    assert top_hit["score"] > 0
    assert top_hit["chunk_id"].startswith("file:")


def test_search_is_reproducible_across_runs_and_stores(sample_vault, tmp_path):
    store_a = tmp_path / "a"
    store_b = tmp_path / "b"
    _index(sample_vault, store_a)
    _index(sample_vault, store_b)
    query = "incremental indexing deletion watcher"
    first = search(store_a, query, k=5, settings=Settings(device="cpu"))
    again = search(store_a, query, k=5, settings=Settings(device="cpu"))
    second_store = search(store_b, query, k=5, settings=Settings(device="cpu"))
    assert first["hits"] == again["hits"]
    assert first["hits"] == second_store["hits"]
    assert [h["chunk_id"] for h in first["hits"]] == [h["chunk_id"] for h in second_store["hits"]]


def test_search_json_serializable(sample_vault, tmp_path):
    store = tmp_path / "store"
    _index(sample_vault, store)
    result = search(store, "wikilinks and aliases", k=2, settings=Settings(device="cpu"))
    json.dumps(result)


def test_lexical_weight_zero_is_pure_vector(sample_vault, tmp_path):
    store = tmp_path / "store"
    _index(sample_vault, store)
    result = search(
        store,
        "embedding cache reuse",
        k=3,
        settings=Settings(device="cpu", lexical_weight=0.0),
    )
    assert result["hits"]
    assert all(hit["lexical_score"] == 0.0 for hit in result["hits"])
    assert all(hit["score"] == hit["vector_score"] for hit in result["hits"])


def test_recall_includes_graph_neighbors(sample_vault, tmp_path):
    store = tmp_path / "store"
    _index(sample_vault, store)
    result = recall(store, "GPU scoring and thermal guard", k=2, settings=Settings(device="cpu"))
    assert result["hits"]
    all_neighbors = [n for hit in result["hits"] for n in hit.get("neighbors", [])]
    assert any(n["relation"] == "wikilink" for n in all_neighbors)
    assert any(n["node_type"] == "tag" for n in all_neighbors)


def test_search_without_index_raises(tmp_path):
    try:
        search(tmp_path / "missing", "query", settings=Settings(device="cpu"))
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("expected FileNotFoundError")


def test_lexical_scores():
    scores = lexical_scores("alpha beta", ["alpha gamma", "nothing"])
    assert scores == [0.5, 0.0]
