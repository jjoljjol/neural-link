---
title: Search Recipes
tags: [guide, search]
---
# Search Recipes

Examples that work with the sample vault.

## Basic search
    neural-link search "cosine similarity ranks vectors" -k 3 --json

## Recall with graph neighbours
    neural-link recall "incremental indexing and deletion" -k 3

## CPU only
    neural-link search "embedding cache" --device cpu

## Smaller GPU memory budget
    neural-link search "gpu scoring" --gpu-memory-mb 512

## Thermal guard
    neural-link index --vault ./example-vault --thermal-guard

Search scores blend vector similarity with a small lexical term. Set
`--device cpu` if you want to compare CPU and GPU results. See
[[Cosine Similarity]] and [[Thermal Limits]].
