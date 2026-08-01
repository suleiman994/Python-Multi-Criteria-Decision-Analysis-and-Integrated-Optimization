"""Marginal value functions and additive consequence models."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from src.mcda.normalization import normalize_weights

Array = np.ndarray


@dataclass(frozen=True)
class PiecewiseLinearValue:
    breakpoints: Array
    values: Array

    def __post_init__(self) -> None:
        x = np.asarray(self.breakpoints, dtype=float)
        y = np.asarray(self.values, dtype=float)
        if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
            raise ValueError("breakpoints and values must be matching vectors")
        if len(x) < 2 or np.any(np.diff(x) <= 0):
            raise ValueError("breakpoints must be strictly increasing")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("value function data must be finite")

    def __call__(self, x: Array | float) -> Array:
        return np.interp(
            np.asarray(x, dtype=float),
            np.asarray(self.breakpoints, dtype=float),
            np.asarray(self.values, dtype=float),
            left=float(self.values[0]),
            right=float(self.values[-1]),
        )

    def slope_at(self, x: float) -> float:
        points = np.asarray(self.breakpoints, dtype=float)
        values = np.asarray(self.values, dtype=float)
        index = int(np.searchsorted(points, x, side="right") - 1)
        index = int(np.clip(index, 0, len(points) - 2))
        return float(
            (values[index + 1] - values[index])
            / (points[index + 1] - points[index])
        )


def linear_value(
    values: Array,
    worst: float,
    best: float,
    clip: bool = True,
) -> Array:
    if best == worst:
        raise ValueError("best and worst must differ")
    result = (np.asarray(values, dtype=float) - worst) / (best - worst)
    return np.clip(result, 0.0, 1.0) if clip else result


def exponential_value(
    values: Array,
    worst: float,
    best: float,
    curvature: float,
) -> Array:
    if best == worst:
        raise ValueError("best and worst must differ")
    normalized = linear_value(values, worst, best, clip=True)
    if abs(curvature) <= 1e-12:
        return normalized
    numerator = np.exp(curvature * normalized) - 1.0
    denominator = np.exp(curvature) - 1.0
    return numerator / denominator


def additive_value(
    marginal_values: Array,
    weights: Array,
) -> Array:
    matrix = np.asarray(marginal_values, dtype=float)
    weights = normalize_weights(weights)
    if matrix.ndim != 2 or matrix.shape[1] != len(weights):
        raise ValueError("marginal values must match weights")
    return matrix @ weights


def apply_value_functions(
    decision_matrix: Array,
    value_functions: list,
) -> Array:
    matrix = np.asarray(decision_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(value_functions):
        raise ValueError("value functions must match matrix columns")
    result = np.zeros_like(matrix)
    for column, function in enumerate(value_functions):
        result[:, column] = function(matrix[:, column])
    return result


def aspiration_value(
    values: Array,
    aspiration: float,
    reservation: float,
    benefit: bool = True,
) -> Array:
    values = np.asarray(values, dtype=float)
    if aspiration == reservation:
        raise ValueError("aspiration and reservation must differ")
    if benefit:
        return np.clip(
            (values - reservation) / (aspiration - reservation),
            0.0,
            1.0,
        )
    return np.clip(
        (reservation - values) / (reservation - aspiration),
        0.0,
        1.0,
    )
