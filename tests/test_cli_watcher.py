import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from neural_link.config import Settings
from neural_link.indexer import VaultIndexer
from neural_link.search import search
from neural_link.watcher import changed_paths, vault_signature, watch

ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args, cwd=None):
    proc = subprocess.run(
        [sys.executable, "-m", "neural_link", *args],
        cwd=str(cwd or ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    return proc


def test_cli_end_to_end_on_sample_vault(tmp_path):
    store = tmp_path / "store"
    vault = ROOT / "example-vault"

    proc = run_cli("index", "--vault", str(vault), "--db", str(store), "--device", "cpu", "--json")
    assert proc.returncode == 0, proc.stderr
    stats = json.loads(proc.stdout)
    assert stats["files_indexed"] == 16
    assert stats["dangling_wikilinks"] == 0
    assert stats["chunks_written"] >= 16

    proc = run_cli("status", "--db", str(store), "--json")
    assert proc.returncode == 0, proc.stderr
    status = json.loads(proc.stdout)
    assert status["graph"]["files"] == 16
    assert status["vectors"]["chunks"] == stats["chunks_written"]
    assert status["vectors"]["documents"] == 16

    proc = run_cli(
        "search", "--db", str(store), "--device", "cpu", "sqlite vector storage", "-k", "3", "--json"
    )
    assert proc.returncode == 0, proc.stderr
    results = json.loads(proc.stdout)
    assert results["hits"]
    assert any("sqlite-storage.md" in hit["path"] for hit in results["hits"])

    proc = run_cli(
        "recall", "--db", str(store), "--device", "cpu", "thermal guard", "-k", "2", "--json"
    )
    assert proc.returncode == 0, proc.stderr
    recall_result = json.loads(proc.stdout)
    assert recall_result["hits"]
    assert "neighbors" in recall_result["hits"][0]

    proc = run_cli("db-guard", "--db", str(store), "--json")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["ok"] is True

    proc = run_cli("metrics", "--db", str(store), "--json")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["vectors"]["documents"] == 16


def test_cli_missing_vault_returns_error(tmp_path):
    proc = run_cli("index", "--vault", str(tmp_path / "nope"), "--db", str(tmp_path / "s"), "--json")
    assert proc.returncode == 2
    assert "not found" in proc.stderr


def test_watcher_detects_change(make_vault, tmp_path):
    vault = make_vault({"a.md": "# A\n\nInitial content.\n"})
    store = tmp_path / "store"
    events = []
    started = threading.Event()

    def on_cycle(payload):
        events.append(payload)
        started.set()

    stop = threading.Event()
    thread = threading.Thread(
        target=watch,
        kwargs={
            "vault": vault,
            "store_dir": store,
            "settings": Settings(device="cpu"),
            "interval": 0.02,
            "debounce": 0.01,
            "stop_event": stop,
            "on_cycle": on_cycle,
        },
        daemon=True,
    )
    thread.start()
    try:
        assert started.wait(timeout=5)
        (vault / "b.md").write_text("# B\n\nBrand new note about thermal limits.\n", encoding="utf-8")
        deadline = time.time() + 10
        while time.time() < deadline and len(events) < 2:
            time.sleep(0.05)
        assert len(events) >= 2
        result = search(store, "brand new thermal limits", k=3, settings=Settings(device="cpu"))
        assert any("b.md" in hit["path"] for hit in result["hits"])
        (vault / "b.md").unlink()
        deadline = time.time() + 10
        while time.time() < deadline:
            result = search(store, "brand new thermal limits", k=3, settings=Settings(device="cpu"))
            if not any("b.md" in hit["path"] for hit in result["hits"]):
                break
            time.sleep(0.05)
        assert not any("b.md" in hit["path"] for hit in result["hits"])
    finally:
        stop.set()
        thread.join(timeout=5)


def test_signature_diff(make_vault):
    vault = make_vault({"a.md": "# A\n", "b.md": "# B\n"})
    first = vault_signature(vault, (".git",))
    assert set(first) == {"a.md", "b.md"}
    (vault / "b.md").write_text("# B changed\n", encoding="utf-8")
    (vault / "c.md").write_text("# C\n", encoding="utf-8")
    second = vault_signature(vault, (".git",))
    diff = changed_paths(first, second)
    assert diff == {"added": ["c.md"], "modified": ["b.md"], "deleted": []}


def test_update_command_after_edit(make_vault, tmp_path):
    vault = make_vault({"a.md": "# A\n\nFirst text.\n"})
    store = tmp_path / "store"
    assert run_cli("index", "--vault", str(vault), "--db", str(store), "--device", "cpu").returncode == 0
    (vault / "a.md").write_text("# A\n\nSecond text about embeddings.\n", encoding="utf-8")
    proc = run_cli("update", "--vault", str(vault), "--db", str(store), "--device", "cpu", "--json")
    assert proc.returncode == 0, proc.stderr
    stats = json.loads(proc.stdout)
    assert stats["files_indexed"] == 1
    assert stats["embeddings_computed"] == 1
