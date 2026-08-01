"""Ranking agreement, stability, and reporting utilities."""

from __future__ import annotations
import time
import numpy as np

Array = np.ndarray


def rank_positions(ranking: Array) -> Array:
    ranking = np.asarray(ranking, dtype=int)
    positions = np.empty_like(ranking)
    positions[ranking] = np.arange(len(ranking))
    return positions


def spearman_rank_correlation(
    ranking_a: Array,
    ranking_b: Array,
) -> float:
    first = rank_positions(ranking_a).astype(float)
    second = rank_positions(ranking_b).astype(float)
    if len(first) != len(second):
        raise ValueError("rankings must have equal length")
    if len(first) < 2:
        return 1.0
    return float(np.corrcoef(first, second)[0, 1])


def kendall_tau(
    ranking_a: Array,
    ranking_b: Array,
) -> float:
    first = rank_positions(ranking_a)
    second = rank_positions(ranking_b)
    if len(first) != len(second):
        raise ValueError("rankings must have equal length")
    concordant = 0
    discordant = 0
    for i in range(len(first)):
        for j in range(i + 1, len(first)):
            sign_a = np.sign(first[i] - first[j])
            sign_b = np.sign(second[i] - second[j])
            if sign_a == sign_b:
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    return float((concordant - discordant) / total) if total else 1.0


def winner_margin(scores: Array, descending: bool = True) -> float:
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores if descending else scores)
    if len(scores) < 2:
        return float("inf")
    return float(
        scores[order[0]] - scores[order[1]]
        if descending
        else scores[order[1]] - scores[order[0]]
    )


def benchmark(function, repetitions: int = 5) -> dict:
    durations = []
    for _ in range(int(repetitions)):
        start = time.perf_counter()
        function()
        durations.append(
            (time.perf_counter() - start) * 1000.0
        )
    values = np.asarray(durations, dtype=float)
    return {
        "mean_runtime_ms": float(np.mean(values)),
        "p95_runtime_ms": float(np.percentile(values, 95)),
        "runtime_jitter_ms": float(np.std(values)),
    }


def top_k_overlap(
    ranking_a: Array,
    ranking_b: Array,
    k: int,
) -> float:
    first = set(np.asarray(ranking_a, dtype=int)[:k].tolist())
    second = set(np.asarray(ranking_b, dtype=int)[:k].tolist())
    return float(len(first & second) / k)
