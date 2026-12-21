---
title: Embeddings
tags: [concepts, vectors]
---
# Embeddings

An embedding turns text into a fixed-length list of numbers. Text with shared
vocabulary gets similar vectors. Similarity is usually measured with cosine
similarity, which compares directions rather than lengths.

This project normalizes every vector to unit length. Then the dot product of
two vectors equals their cosine similarity, so a matrix multiplication gives
all scores at once.

## Local and offline
The built-in embedder uses hashed word and character features. It needs no
model download and gives the same vector for the same text on every machine.
For semantic search, replace it with a transformer model that keeps the same
vector interface. See [[Feature Hashing]], [[Chunking]] and [[Cosine Similarity]].
