"""Tests for MCDA and integrated optimization."""

import numpy as np
import pytest

from src.analysis.metrics import (
    kendall_tau,
    spearman_rank_correlation,
    top_k_overlap,
)
from src.mcda.methods import (
    classify_by_reference_profiles,
    electre_outranking,
    promethee_ii,
    topsis,
    vikor,
    weighted_sum,
)
from src.mcda.normalization import (
    ideal_nadir,
    minmax_normalize,
    normalize_weights,
    target_normalize,
)
from src.mcda.pareto import (
    dominates,
    epsilon_constraint_select,
    pareto_front,
)
from src.mcda.robustness import (
    one_at_a_time_weight_sensitivity,
    rank_acceptability,
    sample_weights_dirichlet,
)
from src.mcda.value_models import (
    PiecewiseLinearValue,
    additive_value,
    exponential_value,
    linear_value,
)
from src.mcda.weights import (
    ahp_weights,
    entropy_weights,
    substitution_coefficients,
)
from src.problems.automation_decision import (
    automation_alternatives,
    consistent_pairwise_from_weights,
    generate_automation_designs,
    reference_profiles,
)


def test_weight_normalization() -> None:
    weights = normalize_weights(np.array([2.0, 3.0, 5.0]))
    assert np.sum(weights) == pytest.approx(1.0)
    assert np.allclose(weights, [0.2, 0.3, 0.5])


def test_minmax_benefit_and_cost() -> None:
    matrix = np.array([
        [1.0, 10.0],
        [3.0, 6.0],
        [2.0, 8.0],
    ])
    normalized = minmax_normalize(
        matrix,
        ["benefit", "cost"],
    )
    assert np.allclose(normalized[0], [0.0, 0.0])
    assert np.allclose(normalized[1], [1.0, 1.0])
    assert np.all((normalized >= 0.0) & (normalized <= 1.0))


def test_target_normalization() -> None:
    matrix = np.array([[10.0], [12.0], [15.0]])
    result = target_normalize(
        matrix,
        targets=np.array([12.0]),
        tolerances=np.array([4.0]),
    )
    assert result[1, 0] == pytest.approx(1.0)
    assert result[0, 0] == pytest.approx(0.5)
    assert result[2, 0] == pytest.approx(0.25)


def test_ideal_nadir() -> None:
    matrix = np.array([
        [2.0, 10.0],
        [5.0, 7.0],
    ])
    ideal, nadir = ideal_nadir(
        matrix,
        ["benefit", "cost"],
    )
    assert np.allclose(ideal, [5.0, 7.0])
    assert np.allclose(nadir, [2.0, 10.0])


def test_ahp_exact_consistency() -> None:
    weights = np.array([0.5, 0.3, 0.2])
    pairwise = weights[:, None] / weights[None, :]
    result = ahp_weights(pairwise)
    assert np.allclose(result["weights"], weights, atol=1e-10)
    assert result["consistency_ratio"] == pytest.approx(0.0, abs=1e-10)
    assert result["consistent"]


def test_ahp_perturbed_still_consistent() -> None:
    data = automation_alternatives()
    pairwise = consistent_pairwise_from_weights(
        data.baseline_weights,
        perturbation=0.08,
    )
    result = ahp_weights(pairwise)
    assert result["consistent"]
    assert result["consistency_ratio"] < 0.1


def test_entropy_weights() -> None:
    matrix = np.array([
        [0.1, 0.5, 0.2],
        [0.3, 0.5, 0.4],
        [0.8, 0.5, 0.9],
    ])
    weights = entropy_weights(matrix)
    assert np.sum(weights) == pytest.approx(1.0)
    assert weights[1] < weights[0]
    assert weights[1] < weights[2]


def test_piecewise_value_and_slope() -> None:
    function = PiecewiseLinearValue(
        np.array([0.0, 5.0, 10.0]),
        np.array([0.0, 0.2, 1.0]),
    )
    assert function(5.0) == pytest.approx(0.2)
    assert function(7.5) == pytest.approx(0.6)
    assert function.slope_at(7.0) == pytest.approx(0.16)


def test_linear_and_exponential_values() -> None:
    values = np.array([0.0, 5.0, 10.0])
    linear = linear_value(values, 0.0, 10.0)
    exponential = exponential_value(
        values,
        0.0,
        10.0,
        curvature=1.2,
    )
    assert np.allclose(linear, [0.0, 0.5, 1.0])
    assert exponential[0] == pytest.approx(0.0)
    assert exponential[-1] == pytest.approx(1.0)


def test_additive_value_and_substitution() -> None:
    matrix = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
    ])
    scores = additive_value(
        matrix,
        np.array([0.7, 0.3]),
    )
    assert np.allclose(scores, [0.7, 0.3])
    coefficients = substitution_coefficients(
        np.array([0.6, 0.4]),
        np.array([2.0, 1.0]),
    )
    assert coefficients[0, 1] == pytest.approx(3.0)
    assert coefficients[1, 0] == pytest.approx(1.0 / 3.0)


def test_weighted_sum_ranking() -> None:
    matrix = np.array([
        [8.0, 5.0],
        [6.0, 3.0],
        [7.0, 7.0],
    ])
    result = weighted_sum(
        matrix,
        np.array([0.6, 0.4]),
        ["benefit", "cost"],
    )
    assert result["ranking"][0] == 0
    assert np.all(np.diff(result["scores"][result["ranking"]]) <= 1e-12)


def test_topsis_and_vikor_rankings() -> None:
    data = automation_alternatives()
    topsis_result = topsis(
        data.matrix,
        data.baseline_weights,
        data.criterion_types,
    )
    vikor_result = vikor(
        data.matrix,
        data.baseline_weights,
        data.criterion_types,
    )
    assert set(topsis_result["ranking"].tolist()) == set(range(len(data.names)))
    assert set(vikor_result["ranking"].tolist()) == set(range(len(data.names)))
    assert np.all(
        (topsis_result["closeness"] >= 0.0)
        & (topsis_result["closeness"] <= 1.0)
    )


def test_promethee_and_electre() -> None:
    data = automation_alternatives()
    promethee = promethee_ii(
        data.matrix,
        data.baseline_weights,
        data.criterion_types,
    )
    electre = electre_outranking(
        data.matrix,
        data.baseline_weights,
        data.criterion_types,
    )
    assert np.sum(promethee["net_flow"]) == pytest.approx(0.0)
    assert np.all(np.diag(electre["outranking"]) == 0)
    assert electre["outranking"].dtype == bool


def test_reference_profile_classification() -> None:
    data = automation_alternatives()
    normalized = minmax_normalize(
        data.matrix,
        data.criterion_types,
    )
    result = classify_by_reference_profiles(
        normalized,
        reference_profiles(),
        data.baseline_weights,
    )
    assert result["categories"].shape == (len(data.names),)
    assert np.all(result["categories"] >= 0)
    assert np.all(result["categories"] <= 3)


def test_pareto_dominance_and_front() -> None:
    matrix = np.array([
        [5.0, 5.0],
        [4.0, 6.0],
        [6.0, 4.0],
        [3.0, 7.0],
    ])
    assert dominates(
        matrix[0],
        matrix[1],
        ["max", "min"],
    )
    front = pareto_front(
        matrix,
        ["max", "min"],
    )
    assert np.array_equal(front["indices"], [2])


def test_epsilon_constraint() -> None:
    primary = np.array([5.0, 3.0, 2.0, 4.0])
    constraints = np.array([
        [8.0, 2.0],
        [6.0, 5.0],
        [9.0, 6.0],
        [5.0, 4.0],
    ])
    result = epsilon_constraint_select(
        primary,
        constraints,
        thresholds=np.array([6.0, 4.0]),
        primary_sense="min",
        constraint_senses=["<=", ">="],
    )
    assert result["index"] == 1
    assert result["feasible_count"] == 2


def test_dirichlet_weight_samples() -> None:
    samples = sample_weights_dirichlet(
        np.array([0.5, 0.3, 0.2]),
        concentration=40.0,
        sample_count=1000,
        random_state=3,
    )
    assert samples.shape == (1000, 3)
    assert np.allclose(np.sum(samples, axis=1), 1.0)
    assert np.all(samples > 0.0)


def test_rank_acceptability_probabilities() -> None:
    data = automation_alternatives()
    samples = sample_weights_dirichlet(
        data.baseline_weights,
        concentration=30.0,
        sample_count=500,
        random_state=4,
    )
    result = rank_acceptability(
        data.matrix,
        data.criterion_types,
        samples,
    )
    assert np.sum(result["winning_probability"]) == pytest.approx(1.0)
    assert np.allclose(
        np.sum(result["rank_acceptability"], axis=1),
        1.0,
    )
    assert np.allclose(
        np.sum(result["rank_acceptability"], axis=0),
        1.0,
    )


def test_weight_sensitivity_rows() -> None:
    data = automation_alternatives()
    result = one_at_a_time_weight_sensitivity(
        data.matrix,
        data.criterion_types,
        data.baseline_weights,
        criterion_index=0,
        grid=np.array([0.0, 0.3, 0.6]),
    )
    assert len(result["rows"]) == 3
    for row in result["rows"]:
        assert np.sum(row["weights"]) == pytest.approx(1.0)


def test_ranking_agreement_metrics() -> None:
    first = np.array([0, 1, 2, 3])
    second = np.array([0, 1, 2, 3])
    reversed_ranking = np.array([3, 2, 1, 0])
    assert spearman_rank_correlation(first, second) == pytest.approx(1.0)
    assert kendall_tau(first, reversed_ranking) == pytest.approx(-1.0)
    assert top_k_overlap(first, second, 2) == pytest.approx(1.0)


def test_generated_automation_designs() -> None:
    designs = generate_automation_designs(
        sample_count=500,
        random_state=5,
    )
    assert designs["variables"].shape == (500, 6)
    assert designs["consequences"].shape == (500, 6)
    assert np.sum(designs["feasible"]) > 40
    assert np.all(designs["violation"] >= 0.0)
