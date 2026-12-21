import os

from neural_link.accelerator import _read_sysfs_temperature
from neural_link.config import Settings
from neural_link.indexer import VaultIndexer
from neural_link.ops import checkpoint
from neural_link.vectors import open_vectors


def _write_hwmon(root, index, name, temp_mc):
    hwmon = root / f"hwmon{index}"
    hwmon.mkdir(parents=True)
    (hwmon / "name").write_text(name, encoding="utf-8")
    (hwmon / "temp1_input").write_text(str(temp_mc), encoding="utf-8")


def test_temperature_prefers_cpu_package_and_gpu_edge(tmp_path):
    _write_hwmon(tmp_path, 0, "acpitz", 99000)
    _write_hwmon(tmp_path, 1, "k10temp", 85000)
    _write_hwmon(tmp_path, 2, "amdgpu", 61000)
    assert _read_sysfs_temperature(str(tmp_path)) == 85.0


def test_temperature_falls_back_to_other_sensors(tmp_path):
    _write_hwmon(tmp_path, 0, "acpitz", 72000)
    assert _read_sysfs_temperature(str(tmp_path)) == 72.0


def test_mtime_only_change_skips_reparse(make_vault, tmp_path):
    vault = make_vault({"a.md": "# A\n\nHello world.\n"})
    store = tmp_path / "store"
    indexer = VaultIndexer(vault, store, Settings(device="cpu"))
    indexer.run(full=True)
    path = vault / "a.md"
    stat = path.stat()
    os.utime(path, (stat.st_atime + 10, stat.st_mtime + 10))
    stats = indexer.run(full=False)
    assert stats["files_unchanged"] == 1
    assert stats["files_indexed"] == 0
    assert stats["embeddings_computed"] == 0


def test_metrics_orphan_chunks_and_checkpoint(make_vault, tmp_path):
    from neural_link.ops import metrics

    vault = make_vault({"a.md": "# A\n\nText.\n"})
    store = tmp_path / "store"
    VaultIndexer(vault, store, Settings(device="cpu")).run(full=True)
    vectors = open_vectors(store / "vectors.sqlite")
    try:
        with vectors:
            vectors.execute(
                "INSERT INTO chunks (chunk_id, node_id, chunk_index, content, sha256) "
                "VALUES ('ghost#c0', 'file:ghost.md', 0, 'ghost', 'x');"
            )
    finally:
        vectors.close()
    payload = metrics(store)
    assert payload["vectors"]["orphan_chunks"] == 1
    assert payload["vectors"]["orphan_embeddings"] == 0
    result = checkpoint(store)
    assert set(result["databases"]) == {"graph", "vectors"}
    for entry in result["databases"].values():
        assert set(entry) == {"busy", "log", "checkpointed"}
