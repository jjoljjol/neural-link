"""Accelerator selection, GPU-resident scoring, ranking and optional thermal guard.

GPU is the default for embedding, vector scoring and ranking when PyTorch sees a
device (ROCm/HIP or CUDA). CPU is the fallback. No CUDA-only code is used.
"""
from __future__ import annotations

import hashlib
import math
import time
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple


class ThermalAbortError(RuntimeError):
    """Raised when the optional thermal guard hits the abort threshold."""


@dataclass
class DeviceInfo:
    requested: str
    device: str
    backend: str
    name: str
    available: bool
    reason: str
    total_memory_mb: Optional[int] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "requested": self.requested,
            "device": self.device,
            "backend": self.backend,
            "name": self.name,
            "available": self.available,
            "reason": self.reason,
            "total_memory_mb": self.total_memory_mb,
        }


def detect_device(prefer: str = "auto") -> DeviceInfo:
    """Resolve the compute device. Falls back to CPU with a reason."""
    prefer = (prefer or "auto").strip().lower()
    if prefer == "cpu":
        return DeviceInfo(prefer, "cpu", "cpu", "CPU", False, "requested cpu")
    try:
        import torch
    except Exception as exc:
        return DeviceInfo(prefer, "cpu", "cpu", "CPU", False, f"torch unavailable: {type(exc).__name__}")

    try:
        available = bool(torch.cuda.is_available())
    except Exception as exc:
        return DeviceInfo(prefer, "cpu", "cpu", "CPU", False, f"torch device check failed: {exc}")
    if not available:
        return DeviceInfo(prefer, "cpu", "cpu", "CPU", False, "no compatible GPU device found")

    backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
    try:
        name = torch.cuda.get_device_name(0)
    except Exception:
        name = "Unknown GPU"
    total_mb = None
    try:
        props = torch.cuda.get_device_properties(0)
        total_mb = int(props.total_memory // (1024 * 1024))
    except Exception:
        total_mb = None
    return DeviceInfo(prefer, "cuda", backend, name, True, "", total_mb)


def _read_sysfs_temperature(hwmon_root: str = "/sys/class/hwmon") -> Optional[float]:
    """Read the hottest CPU package (k10temp) / GPU edge (amdgpu) temperature.

    Falls back to all hwmon sensors only when neither preferred sensor exists.
    Reading unrelated board or disk sensors can trigger false thermal stops.
    Returns None if no usable sensor is found.
    """
    preferred: List[float] = []
    fallback: List[float] = []
    for hwmon in sorted(Path(hwmon_root).glob("hwmon*")):
        try:
            name = (hwmon / "name").read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        for input_path in hwmon.glob("temp*_input"):
            try:
                raw = input_path.read_text(encoding="utf-8").strip()
                value = int(raw) / 1000.0
            except (OSError, ValueError):
                continue
            if value <= 0:
                continue
            if name in ("k10temp", "amdgpu"):
                preferred.append(value)
            else:
                fallback.append(value)
    values = preferred or fallback
    return max(values) if values else None


class ThermalGuard:
    """Optional temperature guard. Disabled by default.

    When enabled, work pauses at ``pause_c`` (default 88 C) and aborts at
    ``abort_c`` (default 90 C). The guard never changes default behavior.
    """

    def __init__(
        self,
        enabled: bool = False,
        pause_c: float = 88.0,
        abort_c: float = 90.0,
        poll_interval_s: float = 1.0,
        reader: Optional[Callable[[], Optional[float]]] = None,
        sleeper: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.enabled = enabled
        self.pause_c = float(pause_c)
        self.abort_c = float(abort_c)
        self.poll_interval_s = float(poll_interval_s)
        self._reader = reader or _read_sysfs_temperature
        self._sleeper = sleeper or time.sleep
        self.pauses = 0

    def read_temp(self) -> Optional[float]:
        try:
            value = self._reader()
        except Exception:
            return None
        if value is None:
            return None
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        return value

    def check(self) -> Optional[float]:
        """Check temperature. May pause or raise ThermalAbortError."""
        if not self.enabled:
            return None
        while True:
            temp = self.read_temp()
            if temp is None:
                return None
            if temp >= self.abort_c:
                raise ThermalAbortError(
                    f"temperature {temp:.1f}C reached abort threshold {self.abort_c:.1f}C"
                )
            if temp < self.pause_c:
                return temp
            self.pauses += 1
            self._sleeper(self.poll_interval_s)


class GpuEngine:
    """Torch-backed scoring and ranking engine. Holds vectors in device memory."""

    def __init__(self, torch_module, device: str, memory_mb: int = 2048) -> None:
        self.torch = torch_module
        self.device = torch_module.device(device)
        self.memory_mb = max(16, int(memory_mb))
        self.memory_bytes = self.memory_mb * 1024 * 1024

    def rows_per_slab(self, dim: int) -> int:
        """How many float32 rows fit in the configured GPU memory budget."""
        row_bytes = max(4, int(dim) * 4)
        return max(1, self.memory_bytes // row_bytes)

    def score_blobs(self, blobs: Sequence[bytes], dim: int, query: Sequence[float]) -> List[float]:
        """Cosine scores for normalized vectors stored as float32 blobs.

        Rows are streamed to the GPU in slabs so the resident matrix never
        exceeds the configured memory budget.
        """
        torch = self.torch
        total = len(blobs)
        if total == 0:
            return []
        device = self.device
        query_t = torch.tensor(list(query), dtype=torch.float32, device=device)
        slab = self.rows_per_slab(dim)
        scores: List[float] = []
        for start in range(0, total, slab):
            part = blobs[start:start + slab]
            payload = b"".join(part)
            matrix = torch.frombuffer(bytearray(payload), dtype=torch.float32).reshape(len(part), dim)
            matrix = matrix.to(device)
            part_scores = matrix @ query_t
            scores.extend(part_scores.detach().cpu().to(torch.float32).tolist())
        return scores

    def rank_indices(
        self,
        scores: Sequence[float],
        chunk_ids: Sequence[str],
        k: int,
    ) -> List[int]:
        """Rank candidates on device. Scores are quantized to 4 decimals and
        ties are broken by a deterministic hash of the chunk ID."""
        torch = self.torch
        if not scores:
            return []
        k = max(1, min(int(k), len(scores)))
        score_t = torch.tensor(list(scores), dtype=torch.float64)
        quantized = torch.round(score_t * 1e4) / 1e4
        tie = torch.tensor([_tie_fraction(cid) for cid in chunk_ids], dtype=torch.float64)
        key = quantized + tie * 1e-6
        key = key.to(self.device)
        order = torch.argsort(key, descending=True, stable=True)[:k]
        return [int(i) for i in order.detach().cpu().tolist()]


def _tie_fraction(chunk_id: str) -> float:
    digest = hashlib.blake2b(chunk_id.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") / 4294967296.0


def cpu_score_blobs(blobs: Sequence[bytes], dim: int, query: Sequence[float]) -> List[float]:
    """Pure Python cosine scores for normalized float32 blobs."""
    scores: List[float] = []
    query_list = list(query)
    for blob in blobs:
        values = array("f")
        values.frombytes(blob)
        if len(values) != dim:
            # Old or foreign vector size: treat as no match rather than crash.
            scores.append(0.0)
            continue
        total = 0.0
        for a, b in zip(values, query_list):
            total += a * b
        scores.append(total)
    return scores


def cpu_rank_indices(scores: Sequence[float], chunk_ids: Sequence[str], k: int) -> List[int]:
    """CPU ranking with the same quantization and tie rule as the GPU path."""
    if not scores:
        return []
    k = max(1, min(int(k), len(scores)))
    keys = [
        (round(float(score), 4) + _tie_fraction(cid) * 1e-6, -index)
        for index, (score, cid) in enumerate(zip(scores, chunk_ids))
    ]
    order = sorted(range(len(scores)), key=lambda i: keys[i], reverse=True)
    return order[:k]


class Accelerator:
    """Resolved compute runtime shared by indexer and searcher."""

    def __init__(
        self,
        info: DeviceInfo,
        engine: Optional[GpuEngine] = None,
        thermal: Optional[ThermalGuard] = None,
        memory_mb: int = 2048,
    ) -> None:
        self.info = info
        self.engine = engine
        self.thermal = thermal or ThermalGuard(enabled=False)
        self.memory_mb = memory_mb
        self.fallback_reason: Optional[str] = None

    @classmethod
    def create(
        cls,
        prefer: str = "auto",
        memory_mb: int = 2048,
        thermal: Optional[ThermalGuard] = None,
    ) -> "Accelerator":
        info = detect_device(prefer)
        engine = None
        if info.available:
            try:
                import torch

                engine = GpuEngine(torch, info.device, memory_mb)
            except Exception as exc:
                info = DeviceInfo(
                    info.requested, "cpu", "cpu", "CPU", False, f"gpu init failed: {exc}"
                )
        return cls(info, engine, thermal, memory_mb)

    @property
    def device_label(self) -> str:
        if self.engine is not None:
            return f"{self.info.backend}:{self.info.name}"
        return "cpu"

    @property
    def uses_gpu(self) -> bool:
        return self.engine is not None

    def disable_gpu(self, reason: str) -> None:
        self.fallback_reason = reason
        self.engine = None
        self.info = DeviceInfo(self.info.requested, "cpu", "cpu", "CPU", False, reason)

    def score(self, blobs: Sequence[bytes], dim: int, query: Sequence[float]) -> List[float]:
        """Score vectors on GPU by default, CPU fallback on failure."""
        self.thermal.check()
        if self.engine is not None:
            try:
                return self.engine.score_blobs(blobs, dim, query)
            except Exception as exc:
                self.disable_gpu(f"{type(exc).__name__}: {exc}")
        return cpu_score_blobs(blobs, dim, query)

    def rank(self, scores: Sequence[float], chunk_ids: Sequence[str], k: int) -> List[int]:
        """Rank results on GPU by default, CPU fallback on failure."""
        self.thermal.check()
        if self.engine is not None:
            try:
                return self.engine.rank_indices(scores, chunk_ids, k)
            except Exception as exc:
                self.disable_gpu(f"{type(exc).__name__}: {exc}")
        return cpu_rank_indices(scores, chunk_ids, k)
