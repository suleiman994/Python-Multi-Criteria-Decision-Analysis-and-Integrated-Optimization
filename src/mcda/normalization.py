"""Consequence-matrix validation and criterion normalization."""

from __future__ import annotations
import numpy as np

Array = np.ndarray


def validate_decision_matrix(
    matrix: Array,
    criterion_types: list[str] | Array,
) -> tuple[Array, np.ndarray]:
    matrix = np.asarray(matrix, dtype=float)
    types = np.asarray(criterion_types, dtype=str)
    if matrix.ndim != 2:
        raise ValueError("decision matrix must be two-dimensional")
    if matrix.shape[1] != len(types):
        raise ValueError("criterion_types must match matrix columns")
    if not np.isfinite(matrix).all():
        raise ValueError("decision matrix must contain finite values")
    normalized_types = np.char.lower(types)
    if not np.all(np.isin(normalized_types, ["benefit", "cost"])):
        raise ValueError("criterion types must be benefit or cost")
    return matrix, normalized_types


def minmax_normalize(
    matrix: Array,
    criterion_types: list[str] | Array,
) -> Array:
    matrix, types = validate_decision_matrix(matrix, criterion_types)
    minimum = np.min(matrix, axis=0)
    maximum = np.max(matrix, axis=0)
    span = maximum - minimum
    span = np.where(span <= np.finfo(float).eps, 1.0, span)
    normalized = (matrix - minimum) / span
    cost_mask = types == "cost"
    normalized[:, cost_mask] = 1.0 - normalized[:, cost_mask]
    return normalized


def vector_normalize(
    matrix: Array,
    criterion_types: list[str] | Array,
) -> Array:
    matrix, types = validate_decision_matrix(matrix, criterion_types)
    norm = np.linalg.norm(matrix, axis=0)
    norm = np.where(norm <= np.finfo(float).eps, 1.0, norm)
    normalized = matrix / norm
    cost_mask = types == "cost"
    # Transform costs so larger normalized values are always preferred.
    for column in np.where(cost_mask)[0]:
        values = normalized[:, column]
        normalized[:, column] = np.max(values) - values
        local_norm = np.linalg.norm(normalized[:, column])
        if local_norm > np.finfo(float).eps:
            normalized[:, column] /= local_norm
    return normalized


def target_normalize(
    matrix: Array,
    targets: Array,
    tolerances: Array,
) -> Array:
    matrix = np.asarray(matrix, dtype=float)
    targets = np.asarray(targets, dtype=float)
    tolerances = np.asarray(tolerances, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(targets):
        raise ValueError("targets must match matrix columns")
    if tolerances.shape != targets.shape or np.any(tolerances <= 0):
        raise ValueError("tolerances must be positive and match targets")
    deviation = np.abs(matrix - targets) / tolerances
    return np.clip(1.0 - deviation, 0.0, 1.0)


def ideal_nadir(
    matrix: Array,
    criterion_types: list[str] | Array,
) -> tuple[Array, Array]:
    matrix, types = validate_decision_matrix(matrix, criterion_types)
    ideal = np.empty(matrix.shape[1], dtype=float)
    nadir = np.empty(matrix.shape[1], dtype=float)
    for column, criterion_type in enumerate(types):
        if criterion_type == "benefit":
            ideal[column] = np.max(matrix[:, column])
            nadir[column] = np.min(matrix[:, column])
        else:
            ideal[column] = np.min(matrix[:, column])
            nadir[column] = np.max(matrix[:, column])
    return ideal, nadir


def normalize_weights(weights: Array) -> Array:
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or len(weights) == 0:
        raise ValueError("weights must be a nonempty vector")
    if np.any(weights < 0) or np.sum(weights) <= 0:
        raise ValueError("weights must be nonnegative with positive sum")
    return weights / np.sum(weights)
