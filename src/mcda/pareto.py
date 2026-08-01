"""Pareto dominance, frontier extraction, and compromise selection."""

from __future__ import annotations
import numpy as np

Array = np.ndarray


def orient_objectives(
    matrix: Array,
    objective_types: list[str] | Array,
) -> Array:
    matrix = np.asarray(matrix, dtype=float)
    types = np.asarray(objective_types, dtype=str)
    if matrix.ndim != 2 or matrix.shape[1] != len(types):
        raise ValueError("objective types must match matrix columns")
    oriented = matrix.copy()
    for column, objective_type in enumerate(np.char.lower(types)):
        if objective_type == "min":
            oriented[:, column] *= -1.0
        elif objective_type != "max":
            raise ValueError("objective types must be min or max")
    return oriented


def dominates(
    first: Array,
    second: Array,
    objective_types: list[str] | Array,
    tolerance: float = 1e-12,
) -> bool:
    oriented = orient_objectives(
        np.vstack([first, second]),
        objective_types,
    )
    return bool(
        np.all(oriented[0] >= oriented[1] - tolerance)
        and np.any(oriented[0] > oriented[1] + tolerance)
    )


def pareto_front(
    matrix: Array,
    objective_types: list[str] | Array,
) -> dict:
    matrix = np.asarray(matrix, dtype=float)
    oriented = orient_objectives(matrix, objective_types)
    count = len(matrix)
    efficient = np.ones(count, dtype=bool)
    dominator_count = np.zeros(count, dtype=int)

    for candidate in range(count):
        for competitor in range(count):
            if candidate == competitor:
                continue
            if (
                np.all(oriented[competitor] >= oriented[candidate] - 1e-12)
                and np.any(oriented[competitor] > oriented[candidate] + 1e-12)
            ):
                efficient[candidate] = False
                dominator_count[candidate] += 1

    return {
        "efficient_mask": efficient,
        "indices": np.where(efficient)[0],
        "dominator_count": dominator_count,
    }


def crowding_distance(
    matrix: Array,
    indices: Array,
) -> Array:
    matrix = np.asarray(matrix, dtype=float)
    indices = np.asarray(indices, dtype=int)
    if len(indices) == 0:
        return np.array([], dtype=float)
    values = matrix[indices]
    distance = np.zeros(len(indices), dtype=float)

    for criterion in range(values.shape[1]):
        order = np.argsort(values[:, criterion])
        distance[order[0]] = np.inf
        distance[order[-1]] = np.inf
        span = values[order[-1], criterion] - values[order[0], criterion]
        if abs(span) <= np.finfo(float).eps:
            continue
        for position in range(1, len(order) - 1):
            distance[order[position]] += (
                values[order[position + 1], criterion]
                - values[order[position - 1], criterion]
            ) / span
    return distance


def weighted_sum_select(
    normalized_benefit_matrix: Array,
    weights: Array,
) -> dict:
    matrix = np.asarray(normalized_benefit_matrix, dtype=float)
    weights = np.asarray(weights, dtype=float)
    weights = weights / np.sum(weights)
    scores = matrix @ weights
    index = int(np.argmax(scores))
    return {
        "index": index,
        "score": float(scores[index]),
        "scores": scores,
    }


def epsilon_constraint_select(
    primary_objective: Array,
    constraints: Array,
    thresholds: Array,
    primary_sense: str = "min",
    constraint_senses: list[str] | Array | None = None,
) -> dict:
    primary = np.asarray(primary_objective, dtype=float)
    constraints = np.asarray(constraints, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)
    if constraints.ndim != 2 or len(primary) != constraints.shape[0]:
        raise ValueError("constraints must match primary objective rows")
    if thresholds.shape != (constraints.shape[1],):
        raise ValueError("thresholds must match constraints")
    if constraint_senses is None:
        senses = np.full(constraints.shape[1], "<=")
    else:
        senses = np.asarray(constraint_senses, dtype=str)
        if senses.shape != thresholds.shape:
            raise ValueError("constraint senses must match thresholds")

    feasible = np.ones(len(primary), dtype=bool)
    for column, sense in enumerate(senses):
        if sense == "<=":
            feasible &= constraints[:, column] <= thresholds[column] + 1e-12
        elif sense == ">=":
            feasible &= constraints[:, column] >= thresholds[column] - 1e-12
        else:
            raise ValueError("constraint senses must be <= or >=")

    feasible_indices = np.where(feasible)[0]
    if len(feasible_indices) == 0:
        return {
            "index": None,
            "feasible_mask": feasible,
            "feasible_count": 0,
        }

    if primary_sense == "min":
        selected = feasible_indices[
            np.argmin(primary[feasible_indices])
        ]
    elif primary_sense == "max":
        selected = feasible_indices[
            np.argmax(primary[feasible_indices])
        ]
    else:
        raise ValueError("primary_sense must be min or max")

    return {
        "index": int(selected),
        "feasible_mask": feasible,
        "feasible_count": int(np.sum(feasible)),
        "primary_value": float(primary[selected]),
    }


def knee_point_2d(
    points: Array,
    objective_types: list[str] | Array,
) -> int:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("knee_point_2d requires two objectives")
    oriented = orient_objectives(points, objective_types)
    minimum = np.min(oriented, axis=0)
    maximum = np.max(oriented, axis=0)
    normalized = (oriented - minimum) / np.where(
        maximum - minimum > np.finfo(float).eps,
        maximum - minimum,
        1.0,
    )
    first = normalized[np.argmin(normalized[:, 0])]
    second = normalized[np.argmax(normalized[:, 0])]
    line = second - first
    denominator = np.linalg.norm(line)
    if denominator <= np.finfo(float).eps:
        return 0
    distance = np.abs(
        line[0] * (first[1] - normalized[:, 1])
        - (first[0] - normalized[:, 0]) * line[1]
    ) / denominator
    return int(np.argmax(distance))
