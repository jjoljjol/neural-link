---
title: Chunking
tags: [concepts, indexing]
---
# Chunking

Long notes are split into chunks before embedding. A chunk is the unit of
search: the engine returns the best matching chunks and the note paths they
belong to.

## Rules used here
- Split the document body into paragraphs and heading blocks.
- Merge small blocks until the chunk reaches the size limit.
- Split oversized blocks on sentence boundaries, then on spaces.
- The default limit is 800 characters.

Chunk IDs are formed from the note path and the chunk index, for example
`file:concepts/chunking.md#c0`. Because chunking is deterministic, the same
text always produces the same chunk IDs. See [[Embeddings]] and
[[Incremental Indexing]].
