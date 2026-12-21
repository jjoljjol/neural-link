from neural_link.graph import open_graph, graph_metrics
from neural_link.indexer import VaultIndexer


def test_resolved_wikilinks_create_edges(make_vault, tmp_path):
    vault = make_vault(
        {
            "a.md": "---\ntitle: A\ntags: [x]\n---\n# A\n\nSee [[B|bee]] and [[B#Part]].\n",
            "sub/b.md": "---\ntitle: B\n---\n# B\n\nBack to [[A]].\n",
        }
    )
    store = tmp_path / "store"
    VaultIndexer(vault, store, None).run(full=True)
    graph = open_graph(store / "graph.sqlite")
    try:
        metrics = graph_metrics(graph)
        assert metrics["files"] == 2
        assert metrics["stub_wikilinks"] == 0
        rows = graph.execute(
            "SELECT source_id, target_id, weight FROM edges WHERE relation = 'wikilink' ORDER BY source_id, target_id;"
        ).fetchall()
        assert [(r[0], r[1]) for r in rows] == [
            ("file:a.md", "file:sub/b.md"),
            ("file:sub/b.md", "file:a.md"),
        ]
        # Two links from a.md to B collapse into one weighted edge.
        assert rows[0][2] == 2.0
        tags = graph.execute(
            "SELECT source_id, target_id FROM edges WHERE relation = 'tag';"
        ).fetchall()
        assert [tuple(r) for r in tags] == [("file:a.md", "tag:x")]
        assert metrics["clusters"] == 1
    finally:
        graph.close()


def test_unresolved_wikilinks_become_stubs_and_resolve_later(make_vault, tmp_path):
    vault = make_vault({"a.md": "# A\n\nLink to [[Future Note]].\n"})
    store = tmp_path / "store"
    indexer = VaultIndexer(vault, store, None)
    stats = indexer.run(full=True)
    assert stats["dangling_wikilinks"] == 1

    graph = open_graph(store / "graph.sqlite")
    try:
        stub = graph.execute(
            "SELECT node_id, status FROM nodes WHERE node_type = 'wiki';"
        ).fetchall()
        assert [tuple(r) for r in stub] == [("wiki:future note", "stub")]
    finally:
        graph.close()

    (vault / "future.md").write_text("# Future Note\n\nContent.\n", encoding="utf-8")
    stats = indexer.run(full=False)
    assert stats["files_indexed"] == 1
    graph = open_graph(store / "graph.sqlite")
    try:
        assert graph.execute("SELECT count(*) FROM nodes WHERE node_type = 'wiki';").fetchone()[0] == 0
        edge = graph.execute(
            "SELECT target_id FROM edges WHERE source_id = 'file:a.md' AND relation = 'wikilink';"
        ).fetchone()
        assert edge[0] == "file:future.md"
    finally:
        graph.close()


def test_stub_removed_when_link_deleted(make_vault, tmp_path):
    vault = make_vault({"a.md": "# A\n\n[[Missing]]\n"})
    store = tmp_path / "store"
    indexer = VaultIndexer(vault, store, None)
    indexer.run(full=True)
    (vault / "a.md").write_text("# A\n\nNo links now.\n", encoding="utf-8")
    indexer.run(full=False)
    graph = open_graph(store / "graph.sqlite")
    try:
        assert graph.execute("SELECT count(*) FROM nodes WHERE node_type = 'wiki';").fetchone()[0] == 0
        assert graph_metrics(graph)["edges"] == 0
    finally:
        graph.close()
