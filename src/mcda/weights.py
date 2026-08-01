"""Preference weights, AHP, entropy weights, and substitution coefficients."""

from __future__ import annotations
import numpy as np

from src.mcda.normalization import normalize_weights

Array = np.ndarray

_RANDOM_INDEX = {
    1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12,
    6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49,
    11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57, 15: 1.59,
}


def direct_weights(raw_weights: Array) -> Array:
    return normalize_weights(raw_weights)


def ahp_weights(pairwise_matrix: Array) -> dict:
    matrix = np.asarray(pairwise_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("pairwise matrix must be square")
    size = matrix.shape[0]
    if np.any(matrix <= 0):
        raise ValueError("pairwise comparisons must be positive")
    if not np.allclose(np.diag(matrix), 1.0, atol=1e-9):
        raise ValueError("pairwise diagonal must equal one")
    if not np.allclose(matrix * matrix.T, 1.0, atol=1e-6):
        raise ValueError("pairwise matrix must be reciprocal")

    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    index = int(np.argmax(eigenvalues.real))
    principal_value = float(eigenvalues[index].real)
    vector = np.abs(eigenvectors[:, index].real)
    weights = normalize_weights(vector)

    consistency_index = (
        (principal_value - size) / (size - 1)
        if size > 1 else 0.0
    )
    random_index = _RANDOM_INDEX.get(size, 1.59)
    consistency_ratio = (
        consistency_index / random_index
        if random_index > 0 else 0.0
    )
    return {
        "weights": weights,
        "principal_eigenvalue": principal_value,
        "consistency_index": float(consistency_index),
        "consistency_ratio": float(consistency_ratio),
        "consistent": bool(consistency_ratio <= 0.10),
    }


def geometric_mean_ahp(pairwise_matrix: Array) -> Array:
    matrix = np.asarray(pairwise_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("pairwise matrix must be square")
    if np.any(matrix <= 0):
        raise ValueError("pairwise comparisons must be positive")
    geometric_means = np.exp(np.mean(np.log(matrix), axis=1))
    return normalize_weights(geometric_means)


def entropy_weights(normalized_matrix: Array) -> Array:
    matrix = np.asarray(normalized_matrix, dtype=float)
    if matrix.ndim != 2 or np.any(matrix < 0):
        raise ValueError("normalized matrix must be nonnegative")
    column_sums = np.sum(matrix, axis=0)
    probabilities = np.divide(
        matrix,
        column_sums,
        out=np.full_like(matrix, 1.0 / len(matrix)),
        where=column_sums > np.finfo(float).eps,
    )
    probabilities = np.clip(probabilities, np.finfo(float).tiny, 1.0)
    entropy = -np.sum(probabilities * np.log(probabilities), axis=0)
    entropy /= np.log(len(matrix))
    diversification = 1.0 - entropy
    if np.sum(diversification) <= np.finfo(float).eps:
        return np.full(matrix.shape[1], 1.0 / matrix.shape[1])
    return normalize_weights(diversification)


def substitution_coefficients(
    weights: Array,
    marginal_slopes: Array | None = None,
) -> Array:
    weights = normalize_weights(weights)
    if marginal_slopes is None:
        marginal_slopes = np.ones_like(weights)
    slopes = np.asarray(marginal_slopes, dtype=float)
    if slopes.shape != weights.shape or np.any(slopes <= 0):
        raise ValueError("marginal slopes must be positive and match weights")

    marginal_values = weights * slopes
    size = len(weights)
    coefficients = np.full((size, size), np.nan)
    for first in range(size):
        for second in range(size):
            if first != second:
                # Units of criterion second required to compensate one unit of first.
                coefficients[first, second] = (
                    marginal_values[first] / marginal_values[second]
                )
    return coefficients


def swing_weights(
    swing_scores: Array,
) -> Array:
    return normalize_weights(swing_scores)
