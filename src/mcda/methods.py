"""MCDA ranking, compromise, outranking, and reference-profile methods."""

from __future__ import annotations
import numpy as np

from src.mcda.normalization import (
    minmax_normalize,
    normalize_weights,
    vector_normalize,
)

Array = np.ndarray


def weighted_sum(
    matrix: Array,
    weights: Array,
    criterion_types: list[str] | Array,
    normalization: str = "minmax",
) -> dict:
    if normalization == "minmax":
        normalized = minmax_normalize(matrix, criterion_types)
    elif normalization == "vector":
        normalized = vector_normalize(matrix, criterion_types)
    else:
        raise ValueError("normalization must be minmax or vector")
    weights = normalize_weights(weights)
    scores = normalized @ weights
    ranking = np.argsort(-scores)
    return {
        "normalized_matrix": normalized,
        "scores": scores,
        "ranking": ranking,
    }


def topsis(
    matrix: Array,
    weights: Array,
    criterion_types: list[str] | Array,
) -> dict:
    normalized = vector_normalize(matrix, criterion_types)
    weights = normalize_weights(weights)
    weighted = normalized * weights
    ideal = np.max(weighted, axis=0)
    anti_ideal = np.min(weighted, axis=0)
    distance_ideal = np.linalg.norm(weighted - ideal, axis=1)
    distance_anti = np.linalg.norm(weighted - anti_ideal, axis=1)
    closeness = np.divide(
        distance_anti,
        distance_ideal + distance_anti,
        out=np.full_like(distance_anti, 0.5),
        where=(distance_ideal + distance_anti) > np.finfo(float).eps,
    )
    return {
        "normalized_matrix": normalized,
        "weighted_matrix": weighted,
        "ideal": ideal,
        "anti_ideal": anti_ideal,
        "distance_to_ideal": distance_ideal,
        "distance_to_anti_ideal": distance_anti,
        "closeness": closeness,
        "ranking": np.argsort(-closeness),
    }


def vikor(
    matrix: Array,
    weights: Array,
    criterion_types: list[str] | Array,
    compromise_weight: float = 0.5,
) -> dict:
    if not 0.0 <= compromise_weight <= 1.0:
        raise ValueError("compromise_weight must be in [0, 1]")
    normalized = minmax_normalize(matrix, criterion_types)
    weights = normalize_weights(weights)
    regret_terms = weights * (1.0 - normalized)
    utility = np.sum(regret_terms, axis=1)
    regret = np.max(regret_terms, axis=1)

    u_best, u_worst = np.min(utility), np.max(utility)
    r_best, r_worst = np.min(regret), np.max(regret)
    utility_scaled = np.divide(
        utility - u_best,
        u_worst - u_best,
        out=np.zeros_like(utility),
        where=(u_worst - u_best) > np.finfo(float).eps,
    )
    regret_scaled = np.divide(
        regret - r_best,
        r_worst - r_best,
        out=np.zeros_like(regret),
        where=(r_worst - r_best) > np.finfo(float).eps,
    )
    compromise = (
        compromise_weight * utility_scaled
        + (1.0 - compromise_weight) * regret_scaled
    )
    return {
        "normalized_matrix": normalized,
        "utility": utility,
        "regret": regret,
        "compromise": compromise,
        "ranking": np.argsort(compromise),
    }


def promethee_ii(
    matrix: Array,
    weights: Array,
    criterion_types: list[str] | Array,
    preference_thresholds: Array | None = None,
) -> dict:
    normalized = minmax_normalize(matrix, criterion_types)
    weights = normalize_weights(weights)
    alternatives, criteria = normalized.shape
    if preference_thresholds is None:
        thresholds = np.full(criteria, 0.2)
    else:
        thresholds = np.asarray(preference_thresholds, dtype=float)
        if thresholds.shape != (criteria,) or np.any(thresholds <= 0):
            raise ValueError("preference thresholds must be positive")
    preference = np.zeros((alternatives, alternatives), dtype=float)

    for first in range(alternatives):
        for second in range(alternatives):
            if first == second:
                continue
            difference = normalized[first] - normalized[second]
            criterion_preference = np.clip(
                np.maximum(difference, 0.0) / thresholds,
                0.0,
                1.0,
            )
            preference[first, second] = float(
                criterion_preference @ weights
            )

    denominator = max(alternatives - 1, 1)
    positive_flow = np.sum(preference, axis=1) / denominator
    negative_flow = np.sum(preference, axis=0) / denominator
    net_flow = positive_flow - negative_flow
    return {
        "preference_matrix": preference,
        "positive_flow": positive_flow,
        "negative_flow": negative_flow,
        "net_flow": net_flow,
        "ranking": np.argsort(-net_flow),
    }


def electre_outranking(
    matrix: Array,
    weights: Array,
    criterion_types: list[str] | Array,
    concordance_threshold: float = 0.65,
    veto_thresholds: Array | None = None,
) -> dict:
    normalized = minmax_normalize(matrix, criterion_types)
    weights = normalize_weights(weights)
    alternatives, criteria = normalized.shape
    if veto_thresholds is None:
        veto_thresholds = np.full(criteria, 0.65)
    veto_thresholds = np.asarray(veto_thresholds, dtype=float)
    if veto_thresholds.shape != (criteria,) or np.any(veto_thresholds <= 0):
        raise ValueError("veto thresholds must be positive")

    concordance = np.zeros((alternatives, alternatives))
    discordance = np.zeros((alternatives, alternatives))
    outranking = np.zeros((alternatives, alternatives), dtype=bool)

    for first in range(alternatives):
        for second in range(alternatives):
            if first == second:
                continue
            difference = normalized[first] - normalized[second]
            concordance[first, second] = np.sum(
                weights[difference >= -1e-12]
            )
            disadvantages = np.maximum(-difference, 0.0)
            discordance[first, second] = np.max(
                disadvantages / veto_thresholds
            )
            outranking[first, second] = (
                concordance[first, second] >= concordance_threshold
                and np.all(disadvantages <= veto_thresholds + 1e-12)
            )

    net_outranking = (
        np.sum(outranking, axis=1)
        - np.sum(outranking, axis=0)
    )
    return {
        "concordance": concordance,
        "discordance": discordance,
        "outranking": outranking,
        "net_outranking": net_outranking,
        "ranking": np.argsort(-net_outranking),
    }


def classify_by_reference_profiles(
    alternative_values: Array,
    reference_profiles: Array,
    weights: Array,
) -> dict:
    alternatives = np.asarray(alternative_values, dtype=float)
    profiles = np.asarray(reference_profiles, dtype=float)
    weights = normalize_weights(weights)
    if alternatives.ndim != 2 or profiles.ndim != 2:
        raise ValueError("alternatives and profiles must be matrices")
    if alternatives.shape[1] != profiles.shape[1] or alternatives.shape[1] != len(weights):
        raise ValueError("criteria dimensions must match")
    if np.any(np.diff(profiles @ weights) < -1e-12):
        raise ValueError("reference profiles must be ordered from low to high")

    alternative_scores = alternatives @ weights
    profile_scores = profiles @ weights
    categories = np.searchsorted(
        profile_scores,
        alternative_scores,
        side="right",
    )
    return {
        "alternative_scores": alternative_scores,
        "profile_scores": profile_scores,
        "categories": categories,
    }
