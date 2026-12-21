import math

import pytest

from neural_link.accelerator import (
    Accelerator,
    GpuEngine,
    ThermalAbortError,
    ThermalGuard,
    cpu_rank_indices,
    cpu_score_blobs,
    detect_device,
)
from neural_link.config import Settings
from neural_link.embedding import Embedder, encode_cpu, encode_gpu
from neural_link.indexer import VaultIndexer
from neural_link.search import search
from neural_link.vectors import encode_vector


def _has_gpu():
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


requires_gpu = pytest.mark.skipif(not _has_gpu(), reason="no compatible GPU device available")


def test_cpu_preference_and_fallback_reason():
    info = detect_device("cpu")
    assert info.device == "cpu"
    assert info.available is False
    assert info.reason == "requested cpu"


def test_cpu_vectors_are_normalized_and_deterministic():
    texts = ["alpha beta gamma", "alpha beta gamma", "different text"]
    first = encode_cpu(texts, 64)
    second = encode_cpu(texts, 64)
    assert first == second
    assert first[0] == first[1]
    assert first[0] != first[2]
    for vector in first:
        norm = math.sqrt(sum(value * value for value in vector))
        assert abs(norm - 1.0) < 1e-6


@requires_gpu
def test_gpu_and_cpu_embedding_parity():
    import torch

    texts = [
        "knowledge graph nodes and edges",
        "vector search with cosine similarity",
        "incremental indexing keeps caches warm",
        "",
    ]
    cpu_vectors = encode_cpu(texts, 128)
    engine = GpuEngine(torch, "cuda", memory_mb=64)
    gpu_vectors = encode_gpu(engine, texts, 128)
    assert len(gpu_vectors) == len(cpu_vectors)
    for cpu_vec, gpu_vec in zip(cpu_vectors, gpu_vectors):
        assert len(cpu_vec) == len(gpu_vec) == 128
        for a, b in zip(cpu_vec, gpu_vec):
            assert abs(a - b) < 1e-4


@requires_gpu
def test_gpu_scoring_with_small_memory_budget_matches_cpu():
    import torch

    dim = 16
    vectors = encode_cpu(["alpha beta", "gamma delta", "alpha gamma"], dim)
    blobs = [encode_vector(v) for v in vectors]
    query = encode_cpu(["alpha gamma"], dim)[0]
    cpu_scores = cpu_score_blobs(blobs, dim, query)

    engine = GpuEngine(torch, "cuda", memory_mb=64)
    # Force a one-row slab so the streaming path is exercised.
    engine.memory_bytes = dim * 4
    assert engine.rows_per_slab(dim) == 1
    gpu_scores = engine.score_blobs(blobs, dim, query)
    assert len(gpu_scores) == len(cpu_scores)
    for a, b in zip(cpu_scores, gpu_scores):
        assert abs(a - b) < 1e-4


@requires_gpu
def test_gpu_ranking_matches_cpu_ranking():
    import torch

    scores = [0.42, 0.42, 0.7, 0.1, 0.42]
    ids = ["c5", "c1", "c9", "c2", "c3"]
    cpu_order = cpu_rank_indices(scores, ids, 4)
    engine = GpuEngine(torch, "cuda", memory_mb=64)
    gpu_order = engine.rank_indices(scores, ids, 4)
    assert gpu_order == cpu_order
    assert ids[gpu_order[0]] == "c9"
    assert set(gpu_order) == {2, 0, 1, 4}


@requires_gpu
def test_cpu_and_gpu_search_results_match(sample_vault, tmp_path):
    store = tmp_path / "store"
    VaultIndexer(sample_vault, store, Settings(device="cpu")).run(full=True)
    query = "incremental indexing embedding cache"
    cpu_result = search(store, query, k=4, settings=Settings(device="cpu"))
    gpu_result = search(store, query, k=4, settings=Settings(device="cuda"))
    assert gpu_result["device_used"].startswith(("rocm:", "cuda:"))
    assert [h["chunk_id"] for h in cpu_result["hits"]] == [
        h["chunk_id"] for h in gpu_result["hits"]
    ]
    for cpu_hit, gpu_hit in zip(cpu_result["hits"], gpu_result["hits"]):
        assert abs(cpu_hit["score"] - gpu_hit["score"]) < 1e-3


@requires_gpu
def test_embedder_reports_gpu_device():
    embedder = Embedder(dim=64, device="cuda")
    vectors, label = embedder.encode(["alpha beta"])
    assert label.startswith(("rocm:", "cuda:"))
    assert len(vectors[0]) == 64


def test_gpu_failure_falls_back_to_cpu(monkeypatch):
    accel = Accelerator.create("cpu")

    class BrokenEngine:
        torch = None

        def score_blobs(self, *_args, **_kwargs):
            raise RuntimeError("simulated device loss")

        def rank_indices(self, *_args, **_kwargs):
            raise RuntimeError("simulated device loss")

    accel.engine = BrokenEngine()
    blobs = [encode_vector(v) for v in encode_cpu(["alpha", "beta"], 16)]
    query = encode_cpu(["alpha"], 16)[0]
    scores = accel.score(blobs, 16, query)
    assert accel.uses_gpu is False
    assert "simulated device loss" in accel.fallback_reason
    assert len(scores) == 2
    order = accel.rank(scores, ["a", "b"], 1)
    assert len(order) == 1


def test_thermal_guard_pauses_and_aborts():
    temps = iter([89.5, 87.0])
    sleeps = []
    guard = ThermalGuard(
        enabled=True,
        pause_c=88.0,
        abort_c=90.0,
        reader=lambda: next(temps),
        sleeper=sleeps.append,
    )
    assert guard.check() == 87.0
    assert sleeps == [1.0]
    assert guard.pauses == 1

    abort_guard = ThermalGuard(
        enabled=True,
        pause_c=88.0,
        abort_c=90.0,
        reader=lambda: 90.5,
        sleeper=lambda _s: None,
    )
    with pytest.raises(ThermalAbortError):
        abort_guard.check()


def test_thermal_guard_disabled_never_reads_sensor():
    called = []

    def reader():
        called.append(True)
        return 99.0

    guard = ThermalGuard(enabled=False, reader=reader)
    assert guard.check() is None
    assert called == []
