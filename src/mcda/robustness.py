"""Weight uncertainty, rank acceptability, and sensitivity analysis."""

from __future__ import annotations
import numpy as np

from src.mcda.methods import weighted_sum
from src.mcda.normalization import minmax_normalize, normalize_weights

Array = np.ndarray


def sample_weights_dirichlet(
    center_weights: Array,
    concentration: float,
    sample_count: int,
    random_state: int = 0,
) -> Array:
    center = normalize_weights(center_weights)
    if concentration <= 0 or sample_count <= 0:
        raise ValueError("concentration and sample_count must be positive")
    alpha = np.maximum(center * concentration, 1e-6)
    rng = np.random.default_rng(random_state)
    return rng.dirichlet(alpha, size=sample_count)


def rank_acceptability(
    matrix: Array,
    criterion_types: list[str] | Array,
    weight_samples: Array,
) -> dict:
    normalized = minmax_normalize(matrix, criterion_types)
    weights = np.asarray(weight_samples, dtype=float)
    if weights.ndim != 2 or weights.shape[1] != matrix.shape[1]:
        raise ValueError("weight samples must match criteria")
    weights = weights / np.sum(weights, axis=1, keepdims=True)
    score_samples = normalized @ weights.T
    rankings = np.argsort(-score_samples, axis=0)
    alternatives = matrix.shape[0]
    acceptability = np.zeros((alternatives, alternatives), dtype=float)

    for sample in range(weights.shape[0]):
        for rank, alternative in enumerate(rankings[:, sample]):
            acceptability[alternative, rank] += 1.0

    acceptability /= weights.shape[0]
    winning_probability = acceptability[:, 0]
    expected_rank = (
        acceptability
        @ np.arange(1, alternatives + 1, dtype=float)
    )
    return {
        "score_samples": score_samples,
        "rank_acceptability": acceptability,
        "winning_probability": winning_probability,
        "expected_rank": expected_rank,
    }


def one_at_a_time_weight_sensitivity(
    matrix: Array,
    criterion_types: list[str] | Array,
    baseline_weights: Array,
    criterion_index: int,
    grid: Array,
) -> dict:
    baseline = normalize_weights(baseline_weights)
    grid = np.asarray(grid, dtype=float)
    if not 0 <= criterion_index < len(baseline):
        raise ValueError("invalid criterion index")
    if np.any((grid < 0) | (grid > 1)):
        raise ValueError("weight grid must be inside [0, 1]")

    rows = []
    for selected_weight in grid:
        remaining = np.delete(baseline, criterion_index)
        remaining_total = np.sum(remaining)
        new_weights = baseline.copy()
        new_weights[criterion_index] = selected_weight
        if len(remaining) > 0:
            if remaining_total <= np.finfo(float).eps:
                distributed = np.full(
                    len(remaining),
                    (1.0 - selected_weight) / len(remaining),
                )
            else:
                distributed = (
                    remaining / remaining_total * (1.0 - selected_weight)
                )
            new_weights[
                np.arange(len(baseline)) != criterion_index
            ] = distributed
        result = weighted_sum(
            matrix,
            new_weights,
            criterion_types,
        )
        rows.append({
            "selected_weight": float(selected_weight),
            "winner": int(result["ranking"][0]),
            "winner_score": float(
                result["scores"][result["ranking"][0]]
            ),
            "weights": new_weights.copy(),
            "scores": result["scores"].copy(),
        })
    return {"rows": rows}


def rank_reversal_check(
    matrix: Array,
    weights: Array,
    criterion_types: list[str] | Array,
    removed_alternative: int,
) -> dict:
    full = weighted_sum(matrix, weights, criterion_types)
    keep = np.arange(len(matrix)) != removed_alternative
    reduced = weighted_sum(
        np.asarray(matrix)[keep],
        weights,
        criterion_types,
    )
    original_indices = np.where(keep)[0]
    reduced_ranking_original = original_indices[reduced["ranking"]]
    full_without_removed = np.array([
        index for index in full["ranking"]
        if index != removed_alternative
    ])
    return {
        "full_ranking_without_removed": full_without_removed,
        "reduced_ranking_original_indices": reduced_ranking_original,
        "rank_reversal": bool(
            not np.array_equal(
                full_without_removed,
                reduced_ranking_original,
            )
        ),
    }
