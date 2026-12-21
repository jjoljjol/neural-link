from neural_link.config import Settings
from neural_link.graph import open_graph
from neural_link.indexer import VaultIndexer
from neural_link.vectors import open_vectors


def _counts(store):
    vectors = open_vectors(store / "vectors.sqlite")
    graph = open_graph(store / "graph.sqlite")
    try:
        return {
            "docs": vectors.execute("SELECT count(*) FROM documents;").fetchone()[0],
            "chunks": vectors.execute("SELECT count(*) FROM chunks;").fetchone()[0],
            "embeddings": vectors.execute("SELECT count(*) FROM embeddings;").fetchone()[0],
            "nodes": graph.execute("SELECT count(*) FROM nodes;").fetchone()[0],
        }
    finally:
        vectors.close()
        graph.close()


def test_unchanged_files_are_skipped(make_vault, tmp_path):
    vault = make_vault({"a.md": "# A\n\nHello world.\n", "b.md": "# B\n\nOther note.\n"})
    store = tmp_path / "store"
    indexer = VaultIndexer(vault, store, Settings(device="cpu"))
    first = indexer.run(full=True)
    assert first["files_indexed"] == 2
    second = indexer.run(full=False)
    assert second["files_indexed"] == 0
    assert second["files_unchanged"] == 2
    assert second["embeddings_computed"] == 0
    assert second["embeddings_reused"] == 0


def test_modified_file_reuses_unchanged_chunk_vectors(make_vault, tmp_path):
    first_para = "Alpha " + ("knowledge graph nodes edges " * 5)
    second_para = "Beta " + ("vector search scoring matrix " * 5)
    vault = make_vault({"a.md": f"# A\n\n{first_para}\n\n{second_para}\n"})
    store = tmp_path / "store"
    settings = Settings(device="cpu", max_chunk_chars=200, batch_size=4)
    indexer = VaultIndexer(vault, store, settings)
    first = indexer.run(full=True)
    assert first["chunks_written"] == 2
    assert first["embeddings_computed"] == 2

    changed_para = "Gamma " + ("caching reuse embeddings " * 5)
    (vault / "a.md").write_text(f"# A\n\n{first_para}\n\n{changed_para}\n", encoding="utf-8")
    second = indexer.run(full=False)
    assert second["files_indexed"] == 1
    assert second["files_unchanged"] == 0
    assert second["embeddings_computed"] == 1
    assert second["embeddings_reused"] == 1
    assert _counts(store)["embeddings"] == 2


def test_duplicate_content_is_embedded_once(make_vault, tmp_path):
    text = "# Shared\n\nThis exact note appears twice in the vault.\n"
    vault = make_vault({"a.md": text, "b.md": text})
    store = tmp_path / "store"
    indexer = VaultIndexer(vault, store, Settings(device="cpu"))
    stats = indexer.run(full=True)
    assert stats["embeddings_computed"] == 1
    assert stats["embeddings_reused"] == 1
    assert _counts(store)["embeddings"] == 2


def test_deleted_file_is_removed(make_vault, tmp_path):
    vault = make_vault(
        {
            "a.md": "# A\n\n[[B]]\n",
            "b.md": "# B\n\nTarget note.\n",
            "c.md": "# C\n\nStandalone.\n",
        }
    )
    store = tmp_path / "store"
    indexer = VaultIndexer(vault, store, Settings(device="cpu"))
    indexer.run(full=True)
    assert _counts(store)["docs"] == 3

    (vault / "b.md").unlink()
    stats = indexer.run(full=False)
    assert stats["files_deleted"] == 1
    assert _counts(store)["docs"] == 2
    vectors = open_vectors(store / "vectors.sqlite")
    graph = open_graph(store / "graph.sqlite")
    try:
        assert vectors.execute(
            "SELECT count(*) FROM chunks WHERE node_id = 'file:b.md';"
        ).fetchone()[0] == 0
        assert graph.execute(
            "SELECT count(*) FROM nodes WHERE node_id = 'file:b.md';"
        ).fetchone()[0] == 0
        # The link now points to a stub instead of the deleted file.
        edge = graph.execute(
            "SELECT target_id FROM edges WHERE source_id = 'file:a.md' AND relation = 'wikilink';"
        ).fetchone()
        assert edge[0] == "wiki:b"
    finally:
        vectors.close()
        graph.close()


def test_full_rebuild_resets_store(make_vault, tmp_path):
    vault = make_vault({"a.md": "# A\n\nOne.\n"})
    store = tmp_path / "store"
    indexer = VaultIndexer(vault, store, Settings(device="cpu"))
    indexer.run(full=True)
    (vault / "a.md").unlink()
    (vault / "new.md").write_text("# New\n\nTwo.\n", encoding="utf-8")
    stats = indexer.run(full=True)
    assert stats["files_scanned"] == 1
    assert _counts(store)["docs"] == 1
    assert _counts(store)["chunks"] == 1
