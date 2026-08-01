"""Synthetic automation alternatives and integrated design candidates."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class AlternativeSet:
    names: list[str]
    criteria: list[str]
    criterion_types: list[str]
    units: list[str]
    matrix: Array
    baseline_weights: Array


def automation_alternatives() -> AlternativeSet:
    names = [
        "Balanced Servo Cell",
        "High-Speed Delta Cell",
        "Collaborative Safe Cell",
        "Vision-Intensive Cell",
        "Low-Energy Cell",
        "Redundant Sensor Cell",
        "High-Payload Cell",
        "Modular Flexible Cell",
    ]
    criteria = [
        "Throughput",
        "Energy",
        "Capital Cost",
        "Safety",
        "Accuracy",
        "Maintainability",
    ]
    criterion_types = [
        "benefit",
        "cost",
        "cost",
        "benefit",
        "benefit",
        "benefit",
    ]
    units = [
        "parts/hour",
        "kWh/shift",
        "thousand EUR",
        "score",
        "score",
        "score",
    ]
    matrix = np.array([
        [86, 44, 92, 8.2, 8.6, 8.0],
        [118, 67, 108, 6.9, 8.0, 6.8],
        [72, 39, 98, 9.6, 8.3, 8.7],
        [94, 58, 121, 8.7, 9.7, 7.3],
        [68, 28, 79, 8.5, 7.8, 8.1],
        [88, 53, 116, 9.4, 9.1, 7.7],
        [81, 72, 135, 7.5, 8.4, 6.5],
        [78, 42, 101, 8.8, 8.7, 9.5],
    ], dtype=float)
    baseline_weights = np.array(
        [0.24, 0.16, 0.15, 0.20, 0.15, 0.10],
        dtype=float,
    )
    return AlternativeSet(
        names,
        criteria,
        criterion_types,
        units,
        matrix,
        baseline_weights,
    )


def consistent_pairwise_from_weights(
    weights: Array,
    perturbation: float = 0.04,
) -> Array:
    weights = np.asarray(weights, dtype=float)
    matrix = weights[:, None] / weights[None, :]
    if len(weights) >= 4 and perturbation != 0.0:
        matrix[0, 3] *= 1.0 + perturbation
        matrix[3, 0] = 1.0 / matrix[0, 3]
        matrix[1, 4] *= 1.0 - 0.5 * perturbation
        matrix[4, 1] = 1.0 / matrix[1, 4]
    np.fill_diagonal(matrix, 1.0)
    return matrix


def reference_profiles() -> Array:
    """Ordered low/medium/high reference profiles in normalized value space."""
    return np.array([
        [0.25, 0.25, 0.30, 0.35, 0.30, 0.30],
        [0.50, 0.50, 0.50, 0.55, 0.55, 0.50],
        [0.72, 0.70, 0.68, 0.78, 0.75, 0.72],
    ], dtype=float)


def generate_automation_designs(
    sample_count: int = 700,
    random_state: int = 14,
) -> dict:
    rng = np.random.default_rng(random_state)
    speed = rng.uniform(0.45, 1.75, sample_count)
    acceleration = rng.uniform(0.7, 3.4, sample_count)
    sensor_rate = rng.uniform(20.0, 130.0, sample_count)
    redundancy = rng.integers(1, 5, sample_count)
    safety_margin = rng.uniform(0.08, 0.42, sample_count)
    payload = rng.uniform(1.5, 7.5, sample_count)

    cycle_time = (
        5.4 / speed
        + 1.5 / np.sqrt(acceleration)
        + 2.1 / np.sqrt(sensor_rate)
        + 0.10 * payload
    )
    throughput = 3600.0 / cycle_time
    energy = (
        0.85 * speed ** 2
        + 0.24 * acceleration ** 2
        + 0.0032 * sensor_rate
        + 0.16 * payload
        + 0.12 * redundancy
    )
    capital_cost = (
        62.0
        + 15.0 * speed
        + 6.0 * acceleration
        + 0.24 * sensor_rate
        + 8.5 * redundancy
        + 2.7 * payload
    )
    stopping_distance = (
        speed ** 2 / (2.0 * acceleration)
        + 0.018 * speed
    )
    perception_risk = (
        0.16 / np.sqrt(sensor_rate)
        + 0.025 * speed
        + 0.018 / redundancy
    )
    safety_score = np.clip(
        10.0
        - 11.0 * np.maximum(
            stopping_distance + perception_risk - safety_margin,
            0.0,
        )
        - 2.0 * perception_risk,
        0.0,
        10.0,
    )
    accuracy = np.clip(
        6.0
        + 0.018 * sensor_rate
        + 0.45 * np.log1p(redundancy)
        - 0.20 * speed
        - 0.06 * payload,
        0.0,
        10.0,
    )
    thermal = (
        33.0
        + 8.2 * speed ** 2
        + 2.4 * acceleration ** 2
        + 0.038 * sensor_rate
        + 0.7 * payload
    )
    maintainability = np.clip(
        9.4
        - 0.55 * redundancy
        - 0.012 * sensor_rate
        + 0.35 * safety_margin,
        0.0,
        10.0,
    )

    variables = np.column_stack([
        speed,
        acceleration,
        sensor_rate,
        redundancy,
        safety_margin,
        payload,
    ])
    consequences = np.column_stack([
        throughput,
        energy,
        capital_cost,
        safety_score,
        accuracy,
        maintainability,
    ])
    feasible = (
        (thermal <= 78.0)
        & (capital_cost <= 150.0)
        & (stopping_distance + perception_risk <= safety_margin)
        & (throughput >= 350.0)
        & (accuracy >= 6.7)
    )
    violation = np.sqrt(
        np.maximum(thermal - 78.0, 0.0) ** 2
        + np.maximum(capital_cost - 150.0, 0.0) ** 2
        + (
            100.0
            * np.maximum(
                stopping_distance + perception_risk - safety_margin,
                0.0,
            )
        ) ** 2
        + (0.02 * np.maximum(350.0 - throughput, 0.0)) ** 2
        + np.maximum(6.7 - accuracy, 0.0) ** 2
    )
    return {
        "variables": variables,
        "variable_names": [
            "speed",
            "acceleration",
            "sensor_rate",
            "redundancy",
            "safety_margin",
            "payload",
        ],
        "consequences": consequences,
        "criteria": [
            "Throughput",
            "Energy",
            "Capital Cost",
            "Safety",
            "Accuracy",
            "Maintainability",
        ],
        "criterion_types": [
            "benefit",
            "cost",
            "cost",
            "benefit",
            "benefit",
            "benefit",
        ],
        "feasible": feasible,
        "violation": violation,
        "thermal": thermal,
        "stopping_distance": stopping_distance,
        "perception_risk": perception_risk,
    }
