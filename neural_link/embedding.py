"""Deterministic hashed embeddings (no model download, CPU and GPU paths).

The default embedder maps words and character trigrams to a fixed-size vector
with signed feature hashing. It is not a neural language model; it gives stable,
offline similarity that works for any Markdown vault and any GPU/CPU runtime.
The embedder interface (``encode`` -> normalized float vectors) also fits a
transformer model if you plug one in.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import List, Tuple

from .accelerator import Accelerator, ThermalGuard

MODEL_NAME = "hashed-charword-v1"
PROVIDER_NAME = "neural-link-hash"
WORD_RE = re.compile(r"\w+", re.UNICODE)


def _feature_hash(feature: str) -> int:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def text_features(text: str, dim: int) -> List[Tuple[int, float]]:
    """Turn text into (bucket index, signed weight) pairs. Fully deterministic."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    lowered = text.lower()
    counts = {}
    for word in WORD_RE.findall(lowered):
        key = "w:" + word
        counts[key] = counts.get(key, 0.0) + 1.0
        if len(word) >= 4:
            for start in range(len(word) - 2):
                gram = "c:" + word[start:start + 3]
                counts[gram] = counts.get(gram, 0.0) + 0.35
    features: List[Tuple[int, float]] = []
    for feature, count in counts.items():
        hashed = _feature_hash(feature)
        bucket = hashed % dim
        sign = 1.0 if ((hashed >> 63) & 1) == 0 else -1.0
        weight = 1.0 + math.log(count) if count >= 1.0 else count
        features.append((bucket, sign * weight))
    return features


def encode_cpu(texts: List[str], dim: int) -> List[List[float]]:
    """Pure Python encoder. Deterministic and dependency free."""
    vectors: List[List[float]] = []
    for text in texts:
        vec = [0.0] * dim
        for bucket, weight in text_features(text, dim):
            vec[bucket] += weight
        norm = math.sqrt(sum(value * value for value in vec))
        if norm > 0.0:
            vec = [value / norm for value in vec]
        vectors.append(vec)
    return vectors


def encode_gpu(engine, texts: List[str], dim: int) -> List[List[float]]:
    """Torch encoder. Feature extraction is CPU work; accumulation and L2
    normalization run on the selected accelerator device."""
    torch = engine.torch
    if torch is None:
        return encode_cpu(texts, dim)
    if not texts:
        return []

    buckets: List[int] = []
    values: List[float] = []
    segments: List[int] = []
    for index, text in enumerate(texts):
        for bucket, weight in text_features(text, dim):
            buckets.append(bucket)
            values.append(weight)
            segments.append(index)

    device = engine.device
    out = torch.zeros((len(texts), dim), dtype=torch.float32, device=device)
    if buckets:
        index_t = torch.tensor(buckets, dtype=torch.long, device=device)
        value_t = torch.tensor(values, dtype=torch.float32, device=device)
        segment_t = torch.tensor(segments, dtype=torch.long, device=device)
        out.index_put_((segment_t, index_t), value_t, accumulate=True)
    norms = out.norm(dim=1, keepdim=True).clamp_min(1e-12)
    out = out / norms
    return out.detach().cpu().to(torch.float32).tolist()


class Embedder:
    """Embeds text batches on GPU by default, with CPU fallback."""

    def __init__(
        self,
        dim: int,
        device: str = "auto",
        gpu_memory_mb: int = 2048,
        thermal_guard: bool = False,
        thermal_pause_c: float = 88.0,
        thermal_abort_c: float = 90.0,
        accelerator: Accelerator | None = None,
    ) -> None:
        self.dim = dim
        self.model = MODEL_NAME
        self.provider = PROVIDER_NAME
        self.fallback_reason = None
        if accelerator is None:
            guard = ThermalGuard(
                enabled=thermal_guard,
                pause_c=thermal_pause_c,
                abort_c=thermal_abort_c,
            )
            accelerator = Accelerator.create(device, gpu_memory_mb, guard)
        self.accelerator = accelerator

    @property
    def device_label(self) -> str:
        return self.accelerator.device_label

    def encode(self, texts: List[str]) -> Tuple[List[List[float]], str]:
        """Return (vectors, device label). Falls back to CPU if GPU fails."""
        if not texts:
            return [], self.device_label
        accelerator = self.accelerator
        accelerator.thermal.check()
        if accelerator.engine is not None:
            try:
                vectors = encode_gpu(accelerator.engine, texts, self.dim)
                return vectors, accelerator.device_label
            except Exception as exc:  # GPU runtime failure -> CPU fallback
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
                accelerator.disable_gpu(self.fallback_reason)
        return encode_cpu(texts, self.dim), "cpu"

    def encode_batches(self, texts: List[str], batch_size: int) -> Tuple[List[List[float]], str]:
        """Encode texts in batches. Returns (vectors, last device label)."""
        vectors: List[List[float]] = []
        device_label = self.device_label
        batch_size = max(1, int(batch_size))
        for start in range(0, len(texts), batch_size):
            batch_vectors, device_label = self.encode(texts[start:start + batch_size])
            vectors.extend(batch_vectors)
        return vectors, device_label
