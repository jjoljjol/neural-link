---
title: Cosine Similarity
tags: [concepts, vectors, math]
---
# Cosine Similarity

For two vectors a and b:

    cosine(a, b) = (a . b) / (|a| * |b|)

When both vectors have unit length, the denominator is 1 and the score is the
dot product. Scores usually lie between -1 and 1 for general vectors, and
between 0 and 1 for non-negative counts.

## Ranking
Search computes a score for every chunk, combines it with a small lexical
score, then keeps the top k results. Ties are broken by a hash of the chunk ID
so results are repeatable across runs and across CPU and GPU execution.

See [[Embeddings]] and [[Search Recipes]].
