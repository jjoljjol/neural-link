---
title: Embedding Cache
tags: [systems, performance]
---
# Embedding Cache

Every chunk has a content SHA-256. Embeddings are looked up by content hash,
model name and dimension. When a chunk with the same content already has a
vector, the stored blob is copied and the chunk is marked as reused.

## Why it helps
- Editing one paragraph of a long note reuses vectors for other paragraphs.
- Duplicate boilerplate across many notes is embedded once.
- Re-running the indexer after a change computes only new content.

Duplicate content inside one run is also embedded once: unique content is
batched first, then vectors are stored for each chunk.

See [[Incremental Indexing]] and [[GPU Computing]].
