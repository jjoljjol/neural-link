---
title: Feature Hashing
tags: [concepts, vectors]
---
# Feature Hashing

Feature hashing maps a text feature to a fixed number of vector buckets with
a hash function and a sign. It avoids building a large vocabulary and keeps
memory bounded by the vector size.

## What the built-in embedder hashes
- Each lowercase word gets weight 1.
- Character trigrams of words with four or more characters get weight 0.35.
- Repeated features get a logarithmic term so long chunks do not dominate.

Collisions add small noise, which is an accepted trade-off for a fast,
deterministic, offline embedder. If you need semantic similarity, use a
transformer model. See [[Embeddings]].
