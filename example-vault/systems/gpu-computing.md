---
title: GPU Computing
tags: [systems, gpu]
---
# GPU Computing

Writes stay on the CPU: Markdown parsing, SQLite writes and graph updates.
Read-side compute uses the GPU by default when PyTorch sees a device.

## What runs on the GPU
- Embedding accumulation and normalization for text batches.
- Matrix-vector scoring over stored vectors.
- Ranking and top-k selection.

## What stays on the CPU
- Parsing, hashing, chunking and SQLite reads and writes.
- Lexical token checks.
- Final JSON assembly.

The stored vectors are read from SQLite and moved to device memory. A memory
budget option streams rows in slabs, so the same code runs on a small laptop
GPU or a large integrated-memory machine.

This code uses PyTorch's generic device API. The same path works on ROCm
(including gfx1150 integrated GPUs) and CUDA. If no GPU is available or a GPU
call fails, the engine falls back to CPU and records the reason.

See [[Thermal Limits]] and [[Embeddings]].
