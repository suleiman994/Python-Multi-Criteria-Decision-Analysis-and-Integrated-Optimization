"""Computational Methods in Automation — Phase 10."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.metrics import (
    benchmark,
    kendall_tau,
    spearman_rank_correlation,
    top_k_overlap,
    winner_margin,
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
    target_normalize,
    vector_normalize,
)
from src.mcda.pareto import (
    crowding_distance,
    epsilon_constraint_select,
    knee_point_2d,
    pareto_front,
    weighted_sum_select,
)
from src.mcda.robustness import (
    one_at_a_time_weight_sensitivity,
    rank_acceptability,
    rank_reversal_check,
    sample_weights_dirichlet,
)
from src.mcda.value_models import (
    PiecewiseLinearValue,
    additive_value,
    apply_value_functions,
    aspiration_value,
    exponential_value,
    linear_value,
)
from src.mcda.weights import (
    ahp_weights,
    entropy_weights,
    geometric_mean_ahp,
    substitution_coefficients,
    swing_weights,
)
from src.problems.automation_decision import (
    automation_alternatives,
    consistent_pairwise_from_weights,
    generate_automation_designs,
    reference_profiles,
)

FIG = ROOT / "results" / "figures"
ANI = ROOT / "results" / "animations"
MET = ROOT / "results" / "metrics"


def save_map() -> None:
    fig, ax = plt.subplots(figsize=(15.0, 7.0))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 7)
    ax.axis("off")

    blocks = [
        (0.35, "Alternatives and\nConsequences"),
        (2.45, "Preference\nStructure"),
        (4.55, "Normalization and\nValue Models"),
        (6.65, "Weights and\nSubstitution"),
        (8.75, "Ranking and\nOutranking"),
        (10.85, "Sensitivity and\nRobustness"),
        (12.95, "Integrated\nDecision"),
    ]
    for x, label in blocks:
        ax.add_patch(
            plt.Rectangle(
                (x, 4.7), 1.65, 1.0, fill=False, linewidth=1.9
            )
        )
        ax.text(
            x + 0.825,
            5.2,
            label,
            ha="center",
            va="center",
            fontsize=8.6,
        )

    for start in [2.0, 4.1, 6.2, 8.3, 10.4, 12.5]:
        ax.annotate(
            "",
            xy=(start + 0.45, 5.2),
            xytext=(start, 5.2),
            arrowprops={"arrowstyle": "->", "linewidth": 1.4},
        )

    lower = [
        (0.9, "AHP and\nSwing Weights"),
        (3.7, "Value Functions and\nReference Levels"),
        (6.5, "TOPSIS, VIKOR,\nand PROMETHEE"),
        (9.3, "Pareto and\nε-Constraint"),
        (12.1, "Rank Acceptability\nand Robust Choice"),
    ]
    for x, label in lower:
        ax.add_patch(
            plt.Rectangle(
                (x, 1.55), 2.0, 1.0, fill=False, linewidth=1.7
            )
        )
        ax.text(
            x + 1.0,
            2.05,
            label,
            ha="center",
            va="center",
            fontsize=8.8,
        )

    ax.text(
        7.5,
        6.4,
        "Multi-Criteria Decision Analysis and Integrated Optimization",
        ha="center",
        fontsize=18.0,
    )
    ax.text(
        7.5,
        0.55,
        "A defensible decision links consequences, preferences, tradeoffs, ranking methods, Pareto efficiency, and robustness evidence.",
        ha="center",
        fontsize=10.0,
    )
    fig.tight_layout()
    fig.savefig(
        FIG / "01_mcda_integrated_optimization_map.png",
        dpi=190,
    )
    plt.close(fig)


def consequence_normalization_study():
    data = automation_alternatives()
    minmax = minmax_normalize(
        data.matrix,
        data.criterion_types,
    )
    vector = vector_normalize(
        data.matrix,
        data.criterion_types,
    )
    ideal, nadir = ideal_nadir(
        data.matrix,
        data.criterion_types,
    )

    target_values = np.array([92, 45, 100, 9.0, 9.0, 8.5])
    tolerances = np.array([35, 28, 45, 2.2, 2.0, 2.0])
    target_scores = target_normalize(
        data.matrix,
        target_values,
        tolerances,
    )

    rows = []
    for alternative_index, name in enumerate(data.names):
        for criterion_index, criterion in enumerate(data.criteria):
            rows.append({
                "alternative": name,
                "criterion": criterion,
                "raw_value": data.matrix[alternative_index, criterion_index],
                "criterion_type": data.criterion_types[criterion_index],
                "minmax_value": minmax[alternative_index, criterion_index],
                "vector_value": vector[alternative_index, criterion_index],
                "target_value": target_scores[
                    alternative_index,
                    criterion_index,
                ],
                "ideal": ideal[criterion_index],
                "nadir": nadir[criterion_index],
            })
    table = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6))
    image_1 = axes[0].imshow(minmax, aspect="auto", vmin=0, vmax=1)
    axes[0].set_xticks(np.arange(len(data.criteria)))
    axes[0].set_xticklabels(data.criteria, rotation=25, ha="right")
    axes[0].set_yticks(np.arange(len(data.names)))
    axes[0].set_yticklabels(data.names)
    axes[0].set_title("Benefit-Oriented Min–Max Consequences")
    fig.colorbar(image_1, ax=axes[0], label="Normalized value")

    image_2 = axes[1].imshow(target_scores, aspect="auto", vmin=0, vmax=1)
    axes[1].set_xticks(np.arange(len(data.criteria)))
    axes[1].set_xticklabels(data.criteria, rotation=25, ha="right")
    axes[1].set_yticks(np.arange(len(data.names)))
    axes[1].set_yticklabels(data.names)
    axes[1].set_title("Target and Aspiration Satisfaction")
    fig.colorbar(image_2, ax=axes[1], label="Satisfaction")

    fig.tight_layout()
    fig.savefig(
        FIG / "02_consequences_and_normalization.png",
        dpi=190,
    )
    plt.close(fig)
    return table, data, minmax


def ahp_weight_study(data, minmax):
    pairwise = consistent_pairwise_from_weights(
        data.baseline_weights,
        perturbation=0.08,
    )
    ahp = ahp_weights(pairwise)
    geometric = geometric_mean_ahp(pairwise)
    entropy = entropy_weights(minmax)
    swing = swing_weights(
        np.array([95, 62, 58, 84, 71, 45], dtype=float)
    )

    weight_table = pd.DataFrame({
        "criterion": data.criteria,
        "baseline": data.baseline_weights,
        "ahp_eigenvector": ahp["weights"],
        "ahp_geometric": geometric,
        "entropy": entropy,
        "swing": swing,
    })

    consistency_rows = []
    for perturbation in np.linspace(0.0, 1.5, 45):
        matrix = consistent_pairwise_from_weights(
            data.baseline_weights,
            perturbation=float(perturbation),
        )
        result = ahp_weights(matrix)
        consistency_rows.append({
            "perturbation": perturbation,
            "consistency_ratio": result["consistency_ratio"],
            "consistent": result["consistent"],
        })
    consistency = pd.DataFrame(consistency_rows)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    x = np.arange(len(data.criteria))
    width = 0.18
    for index, column in enumerate(
        ["baseline", "ahp_eigenvector", "entropy", "swing"]
    ):
        axes[0].bar(
            x + (index - 1.5) * width,
            weight_table[column],
            width=width,
            label=column,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(data.criteria, rotation=22, ha="right")
    axes[0].set_ylabel("Normalized weight")
    axes[0].set_title(
        f"Preference and Data-Driven Weights | AHP CR={ahp['consistency_ratio']:.3f}"
    )
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(
        consistency["perturbation"],
        consistency["consistency_ratio"],
    )
    axes[1].axhline(0.10, linestyle="--", label="CR=0.10 guideline")
    axes[1].set_xlabel("Reciprocal judgment perturbation")
    axes[1].set_ylabel("Consistency ratio")
    axes[1].set_title("AHP Consistency Sensitivity")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(
        FIG / "03_ahp_weights_and_consistency.png",
        dpi=190,
    )
    plt.close(fig)
    return weight_table, consistency, pairwise, ahp


def value_and_substitution_study(data, ahp):
    value_functions = [
        PiecewiseLinearValue(
            np.array([60, 75, 95, 120]),
            np.array([0.0, 0.25, 0.72, 1.0]),
        ),
        PiecewiseLinearValue(
            np.array([25, 40, 55, 75]),
            np.array([1.0, 0.78, 0.38, 0.0]),
        ),
        PiecewiseLinearValue(
            np.array([75, 95, 115, 140]),
            np.array([1.0, 0.78, 0.35, 0.0]),
        ),
        PiecewiseLinearValue(
            np.array([6.5, 7.5, 8.7, 9.7]),
            np.array([0.0, 0.28, 0.72, 1.0]),
        ),
        PiecewiseLinearValue(
            np.array([7.5, 8.2, 9.0, 9.8]),
            np.array([0.0, 0.30, 0.72, 1.0]),
        ),
        PiecewiseLinearValue(
            np.array([6.0, 7.2, 8.5, 9.7]),
            np.array([0.0, 0.28, 0.72, 1.0]),
        ),
    ]
    marginal = apply_value_functions(
        data.matrix,
        value_functions,
    )
    additive = additive_value(
        marginal,
        ahp["weights"],
    )
    ranking = np.argsort(-additive)

    reference_point = np.array([90, 45, 100, 8.5, 8.8, 8.2])
    slopes = np.array([
        max(abs(function.slope_at(value)), 1e-6)
        for function, value in zip(value_functions, reference_point)
    ])
    substitution = substitution_coefficients(
        ahp["weights"],
        slopes,
    )

    values_table = pd.DataFrame(
        marginal,
        columns=data.criteria,
    )
    values_table.insert(0, "alternative", data.names)
    values_table["additive_value"] = additive
    values_table["rank"] = (
        pd.Series(additive).rank(
            ascending=False,
            method="min",
        ).astype(int)
    )

    substitution_table = pd.DataFrame(
        substitution,
        index=data.criteria,
        columns=data.criteria,
    ).reset_index(names="criterion_lost")

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    throughput_grid = np.linspace(55, 125, 250)
    energy_grid = np.linspace(20, 80, 250)
    safety_grid = np.linspace(6.0, 10.0, 250)
    axes[0].plot(
        throughput_grid,
        value_functions[0](throughput_grid),
        label="Throughput value",
    )
    axes[0].plot(
        energy_grid,
        value_functions[1](energy_grid),
        label="Energy value",
    )
    axes[0].plot(
        safety_grid * 10.0,
        value_functions[3](safety_grid),
        label="Safety value (x-axis ×10)",
    )
    axes[0].set_xlabel("Criterion consequence")
    axes[0].set_ylabel("Marginal value")
    axes[0].set_title("Nonlinear Marginal Value Functions")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    finite_substitution = np.nan_to_num(
        substitution,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    image = axes[1].imshow(
        finite_substitution,
        aspect="auto",
    )
    axes[1].set_xticks(np.arange(len(data.criteria)))
    axes[1].set_xticklabels(data.criteria, rotation=25, ha="right")
    axes[1].set_yticks(np.arange(len(data.criteria)))
    axes[1].set_yticklabels(data.criteria)
    axes[1].set_title("Local Substitution Coefficients")
    fig.colorbar(image, ax=axes[1], label="Compensation ratio")

    fig.tight_layout()
    fig.savefig(
        FIG / "04_value_functions_and_substitution.png",
        dpi=190,
    )
    plt.close(fig)
    return values_table, substitution_table, marginal, ranking


def ranking_method_study(data, ahp, marginal):
    weights = ahp["weights"]
    methods = {
        "Weighted Sum": weighted_sum(
            data.matrix,
            weights,
            data.criterion_types,
        ),
        "TOPSIS": topsis(
            data.matrix,
            weights,
            data.criterion_types,
        ),
        "VIKOR": vikor(
            data.matrix,
            weights,
            data.criterion_types,
            compromise_weight=0.5,
        ),
        "PROMETHEE II": promethee_ii(
            data.matrix,
            weights,
            data.criterion_types,
        ),
    }

    score_lookup = {
        "Weighted Sum": methods["Weighted Sum"]["scores"],
        "TOPSIS": methods["TOPSIS"]["closeness"],
        "VIKOR": -methods["VIKOR"]["compromise"],
        "PROMETHEE II": methods["PROMETHEE II"]["net_flow"],
    }

    rows = []
    for method_name, result in methods.items():
        positions = np.empty(len(data.names), dtype=int)
        positions[result["ranking"]] = np.arange(1, len(data.names) + 1)
        scores = score_lookup[method_name]
        for alternative, name in enumerate(data.names):
            rows.append({
                "method": method_name,
                "alternative": name,
                "score": scores[alternative],
                "rank": positions[alternative],
            })
    table = pd.DataFrame(rows)

    agreement_rows = []
    method_names = list(methods)
    for first_index, first_name in enumerate(method_names):
        for second_name in method_names[first_index + 1:]:
            first_ranking = methods[first_name]["ranking"]
            second_ranking = methods[second_name]["ranking"]
            agreement_rows.append({
                "method_a": first_name,
                "method_b": second_name,
                "spearman": spearman_rank_correlation(
                    first_ranking,
                    second_ranking,
                ),
                "kendall_tau": kendall_tau(
                    first_ranking,
                    second_ranking,
                ),
                "top3_overlap": top_k_overlap(
                    first_ranking,
                    second_ranking,
                    3,
                ),
            })
    agreement = pd.DataFrame(agreement_rows)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    pivot_scores = table.pivot(
        index="alternative",
        columns="method",
        values="score",
    )
    standardized = (
        pivot_scores - pivot_scores.min()
    ) / (
        pivot_scores.max() - pivot_scores.min()
    ).replace(0, 1)
    standardized.plot.bar(ax=axes[0])
    axes[0].set_ylabel("Method-normalized score")
    axes[0].set_title("MCDA Score Comparison")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    pivot_rank = table.pivot(
        index="alternative",
        columns="method",
        values="rank",
    )
    image = axes[1].imshow(
        pivot_rank.to_numpy(),
        aspect="auto",
        vmin=1,
        vmax=len(data.names),
    )
    axes[1].set_xticks(np.arange(len(pivot_rank.columns)))
    axes[1].set_xticklabels(pivot_rank.columns, rotation=25, ha="right")
    axes[1].set_yticks(np.arange(len(pivot_rank.index)))
    axes[1].set_yticklabels(pivot_rank.index)
    axes[1].set_title("Rank Positions Across Methods")
    fig.colorbar(image, ax=axes[1], label="Rank (1 is best)")

    fig.tight_layout()
    fig.savefig(
        FIG / "05_mcda_ranking_methods.png",
        dpi=190,
    )
    plt.close(fig)
    return table, agreement, methods


def pareto_and_integrated_optimization_study(weights):
    designs = generate_automation_designs(
        sample_count=850,
        random_state=14,
    )
    feasible_indices = np.where(designs["feasible"])[0]
    feasible_consequences = designs["consequences"][feasible_indices]
    feasible_variables = designs["variables"][feasible_indices]

    pareto = pareto_front(
        feasible_consequences,
        ["max", "min", "min", "max", "max", "max"],
    )
    pareto_local_indices = pareto["indices"]
    pareto_global_indices = feasible_indices[pareto_local_indices]
    pareto_consequences = designs["consequences"][pareto_global_indices]

    normalized = minmax_normalize(
        feasible_consequences,
        designs["criterion_types"],
    )
    weighted_selection = weighted_sum_select(
        normalized,
        weights,
    )
    weighted_global_index = feasible_indices[
        weighted_selection["index"]
    ]

    cost_threshold = float(
        np.percentile(feasible_consequences[:, 2], 45)
    )
    safety_threshold = float(
        np.percentile(feasible_consequences[:, 3], 55)
    )
    accuracy_threshold = float(
        np.percentile(feasible_consequences[:, 4], 50)
    )
    epsilon = epsilon_constraint_select(
        primary_objective=feasible_consequences[:, 1],
        constraints=feasible_consequences[:, [2, 3, 4]],
        thresholds=np.array([
            cost_threshold,
            safety_threshold,
            accuracy_threshold,
        ]),
        primary_sense="min",
        constraint_senses=["<=", ">=", ">="],
    )
    if epsilon["index"] is None:
        raise RuntimeError("epsilon-constraint selection is empty")
    epsilon_global_index = feasible_indices[epsilon["index"]]

    knee_local = knee_point_2d(
        pareto_consequences[:, [0, 1]],
        ["max", "min"],
    )
    knee_global_index = pareto_global_indices[knee_local]

    selected = {
        "Weighted-sum": int(weighted_global_index),
        "Epsilon-constraint": int(epsilon_global_index),
        "Pareto knee": int(knee_global_index),
    }

    rows = []
    for global_index in feasible_indices:
        consequence = designs["consequences"][global_index]
        rows.append({
            "design_index": int(global_index),
            "pareto_efficient": bool(
                global_index in set(pareto_global_indices.tolist())
            ),
            "throughput": consequence[0],
            "energy": consequence[1],
            "capital_cost": consequence[2],
            "safety": consequence[3],
            "accuracy": consequence[4],
            "maintainability": consequence[5],
        })
    table = pd.DataFrame(rows)

    selected_rows = []
    for method_name, global_index in selected.items():
        consequence = designs["consequences"][global_index]
        variable = designs["variables"][global_index]
        selected_rows.append({
            "method": method_name,
            "design_index": global_index,
            **{
                name: variable[index]
                for index, name in enumerate(
                    designs["variable_names"]
                )
            },
            **{
                criterion.lower().replace(" ", "_"): consequence[index]
                for index, criterion in enumerate(designs["criteria"])
            },
            "thermal": designs["thermal"][global_index],
            "constraint_violation": designs["violation"][global_index],
        })
    selected_table = pd.DataFrame(selected_rows)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.5))
    axes[0].scatter(
        feasible_consequences[:, 0],
        feasible_consequences[:, 1],
        c=feasible_consequences[:, 3],
        s=18,
        alpha=0.35,
        label="feasible designs",
    )
    axes[0].scatter(
        pareto_consequences[:, 0],
        pareto_consequences[:, 1],
        s=34,
        marker="o",
        facecolors="none",
        edgecolors="black",
        label="Pareto-efficient",
    )
    for method_name, global_index in selected.items():
        consequence = designs["consequences"][global_index]
        axes[0].scatter(
            [consequence[0]],
            [consequence[1]],
            marker="*",
            s=145,
            label=method_name,
        )
    axes[0].set_xlabel("Throughput [parts/hour]")
    axes[0].set_ylabel("Energy proxy")
    axes[0].set_title("Pareto Tradeoff and Selected Designs")
    axes[0].grid(True, alpha=0.2)
    axes[0].legend(fontsize=8)

    method_scores = []
    method_labels = []
    for method_name, global_index in selected.items():
        local = int(np.where(feasible_indices == global_index)[0][0])
        method_scores.append(normalized[local])
        method_labels.append(method_name)
    method_scores = np.asarray(method_scores)
    x = np.arange(len(designs["criteria"]))
    width = 0.24
    for index, method_name in enumerate(method_labels):
        axes[1].bar(
            x + (index - 1) * width,
            method_scores[index],
            width=width,
            label=method_name,
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(
        designs["criteria"],
        rotation=25,
        ha="right",
    )
    axes[1].set_ylabel("Benefit-oriented normalized consequence")
    axes[1].set_title("Consequences of Compromise Choices")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(
        FIG / "06_pareto_and_integrated_optimization.png",
        dpi=190,
    )
    plt.close(fig)
    return table, selected_table, designs, feasible_indices, pareto_global_indices


def outranking_reference_study(data, ahp, minmax):
    electre = electre_outranking(
        data.matrix,
        ahp["weights"],
        data.criterion_types,
        concordance_threshold=0.65,
        veto_thresholds=np.array([0.55, 0.55, 0.55, 0.45, 0.45, 0.50]),
    )
    classification = classify_by_reference_profiles(
        minmax,
        reference_profiles(),
        ahp["weights"],
    )

    rows = []
    for alternative, name in enumerate(data.names):
        rows.append({
            "alternative": name,
            "net_outranking": electre["net_outranking"][alternative],
            "category": int(classification["categories"][alternative]),
            "additive_reference_score": (
                classification["alternative_scores"][alternative]
            ),
            "outgoing_outranking": int(
                np.sum(electre["outranking"][alternative])
            ),
            "incoming_outranking": int(
                np.sum(electre["outranking"][:, alternative])
            ),
        })
    table = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    image = axes[0].imshow(
        electre["outranking"].astype(int),
        aspect="auto",
        vmin=0,
        vmax=1,
    )
    axes[0].set_xticks(np.arange(len(data.names)))
    axes[0].set_xticklabels(
        [f"A{index + 1}" for index in range(len(data.names))],
        rotation=0,
    )
    axes[0].set_yticks(np.arange(len(data.names)))
    axes[0].set_yticklabels(
        [f"A{index + 1}: {name}" for index, name in enumerate(data.names)]
    )
    axes[0].set_title("ELECTRE-Style Outranking Relation")
    fig.colorbar(image, ax=axes[0], label="Outranks")

    axes[1].bar(
        table["alternative"],
        table["additive_reference_score"],
    )
    axes[1].scatter(
        table["alternative"],
        table["category"] / 4.0,
        marker="o",
        s=75,
        label="reference category / 4",
    )
    axes[1].set_ylabel("Score")
    axes[1].set_title("Reference-Profile Classification")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(
        FIG / "07_outranking_and_reference_profiles.png",
        dpi=190,
    )
    plt.close(fig)
    return table, electre, classification


def robustness_study(data, ahp, methods):
    weight_samples = sample_weights_dirichlet(
        ahp["weights"],
        concentration=45.0,
        sample_count=5000,
        random_state=25,
    )
    acceptability = rank_acceptability(
        data.matrix,
        data.criterion_types,
        weight_samples,
    )

    sensitivity = one_at_a_time_weight_sensitivity(
        data.matrix,
        data.criterion_types,
        ahp["weights"],
        criterion_index=0,
        grid=np.linspace(0.0, 0.65, 80),
    )
    sensitivity_rows = []
    for row in sensitivity["rows"]:
        sensitivity_rows.append({
            "throughput_weight": row["selected_weight"],
            "winner_index": row["winner"],
            "winner": data.names[row["winner"]],
            "winner_score": row["winner_score"],
            **{
                f"score_{index}": score
                for index, score in enumerate(row["scores"])
            },
        })
    sensitivity_table = pd.DataFrame(sensitivity_rows)

    robustness_table = pd.DataFrame({
        "alternative": data.names,
        "winning_probability": acceptability["winning_probability"],
        "expected_rank": acceptability["expected_rank"],
    })
    robustness_table["baseline_rank"] = (
        pd.Series(
            methods["Weighted Sum"]["scores"]
        )
        .rank(ascending=False, method="min")
        .astype(int)
    )

    reversal_rows = []
    for removed in range(len(data.names)):
        check = rank_reversal_check(
            data.matrix,
            ahp["weights"],
            data.criterion_types,
            removed,
        )
        reversal_rows.append({
            "removed_alternative": data.names[removed],
            "rank_reversal": check["rank_reversal"],
            "full_without_removed": ";".join(
                map(str, check["full_ranking_without_removed"])
            ),
            "recomputed_ranking": ";".join(
                map(str, check["reduced_ranking_original_indices"])
            ),
        })
    reversal_table = pd.DataFrame(reversal_rows)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    axes[0].bar(
        robustness_table["alternative"],
        robustness_table["winning_probability"],
    )
    axes[0].set_ylabel("Probability of rank 1")
    axes[0].set_title("Rank Acceptability Under Weight Uncertainty")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(True, axis="y", alpha=0.3)

    winner_codes = pd.Categorical(
        sensitivity_table["winner"],
        categories=data.names,
    ).codes
    axes[1].scatter(
        sensitivity_table["throughput_weight"],
        winner_codes,
        c=winner_codes,
        cmap="tab10",
        s=32,
    )
    axes[1].set_yticks(np.arange(len(data.names)))
    axes[1].set_yticklabels(data.names)
    axes[1].set_xlabel("Throughput weight")
    axes[1].set_title("Winner Changes Under Weight Variation")
    axes[1].grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        FIG / "08_sensitivity_and_rank_robustness.png",
        dpi=190,
    )
    plt.close(fig)
    return robustness_table, sensitivity_table, reversal_table, acceptability


def integrated_final_decision(
    designs,
    feasible_indices,
    pareto_global_indices,
    baseline_weights,
):
    pareto_consequences = designs["consequences"][
        pareto_global_indices
    ]
    pareto_variables = designs["variables"][
        pareto_global_indices
    ]

    # Preserve boundary alternatives and diverse interior alternatives.
    distances = crowding_distance(
        pareto_consequences,
        np.arange(len(pareto_consequences)),
    )
    finite_distance = np.where(
        np.isfinite(distances),
        distances,
        np.max(distances[np.isfinite(distances)]) + 1.0
        if np.any(np.isfinite(distances))
        else 1.0,
    )
    representative_count = min(14, len(pareto_global_indices))
    representative_local = np.argsort(-finite_distance)[:representative_count]
    representative_global = pareto_global_indices[
        representative_local
    ]
    matrix = designs["consequences"][
        representative_global
    ]
    names = [f"D{index:03d}" for index in representative_global]

    weighted = weighted_sum(
        matrix,
        baseline_weights,
        designs["criterion_types"],
    )
    topsis_result = topsis(
        matrix,
        baseline_weights,
        designs["criterion_types"],
    )
    vikor_result = vikor(
        matrix,
        baseline_weights,
        designs["criterion_types"],
    )
    promethee_result = promethee_ii(
        matrix,
        baseline_weights,
        designs["criterion_types"],
    )

    weight_samples = sample_weights_dirichlet(
        baseline_weights,
        concentration=55.0,
        sample_count=3500,
        random_state=51,
    )
    robust = rank_acceptability(
        matrix,
        designs["criterion_types"],
        weight_samples,
    )

    method_winners = {
        "Weighted Sum": int(weighted["ranking"][0]),
        "TOPSIS": int(topsis_result["ranking"][0]),
        "VIKOR": int(vikor_result["ranking"][0]),
        "PROMETHEE II": int(promethee_result["ranking"][0]),
        "Robust Probability": int(
            np.argmax(robust["winning_probability"])
        ),
    }
    vote_count = np.bincount(
        list(method_winners.values()),
        minlength=len(names),
    )
    robust_choice = int(
        np.lexsort(
            (
                -robust["winning_probability"],
                -vote_count,
            )
        )[0]
    )
    # Lexsort above sorts ascending; explicitly select highest vote then probability.
    robust_choice = int(
        max(
            range(len(names)),
            key=lambda index: (
                vote_count[index],
                robust["winning_probability"][index],
                weighted["scores"][index],
            ),
        )
    )

    rows = []
    normalized = minmax_normalize(
        matrix,
        designs["criterion_types"],
    )
    for local_index, global_index in enumerate(
        representative_global
    ):
        rows.append({
            "alternative": names[local_index],
            "design_index": int(global_index),
            "method_votes": int(vote_count[local_index]),
            "winning_probability": robust[
                "winning_probability"
            ][local_index],
            "expected_rank": robust["expected_rank"][local_index],
            "weighted_sum": weighted["scores"][local_index],
            "topsis": topsis_result["closeness"][local_index],
            "vikor": vikor_result["compromise"][local_index],
            "promethee": promethee_result["net_flow"][local_index],
            "selected_integrated": bool(
                local_index == robust_choice
            ),
            **{
                criterion.lower().replace(" ", "_"): matrix[
                    local_index,
                    criterion_index,
                ]
                for criterion_index, criterion in enumerate(
                    designs["criteria"]
                )
            },
            **{
                variable: designs["variables"][
                    global_index,
                    variable_index,
                ]
                for variable_index, variable in enumerate(
                    designs["variable_names"]
                )
            },
        })
    table = pd.DataFrame(rows)

    method_rows = pd.DataFrame([
        {
            "method": method,
            "winner": names[index],
            "design_index": int(
                representative_global[index]
            ),
        }
        for method, index in method_winners.items()
    ])

    selected_normalized = normalized[robust_choice]
    selected_global = representative_global[robust_choice]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.5))
    axes[0].bar(
        table["alternative"],
        table["method_votes"],
        label="method votes",
    )
    axes[0].plot(
        table["alternative"],
        table["winning_probability"],
        marker="o",
        label="winning probability",
    )
    axes[0].scatter(
        [names[robust_choice]],
        [vote_count[robust_choice]],
        marker="*",
        s=150,
        label="integrated choice",
    )
    axes[0].set_ylabel("Votes / probability")
    axes[0].set_title("Method Consensus and Robust Acceptability")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend()

    axes[1].bar(
        designs["criteria"],
        selected_normalized,
    )
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("Benefit-oriented normalized consequence")
    axes[1].set_title(
        f"Integrated Selection {names[robust_choice]} | global design {selected_global}"
    )
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        FIG / "09_integrated_automation_decision.png",
        dpi=190,
    )
    plt.close(fig)
    return table, method_rows, names, matrix, robust_choice


def save_weight_sensitivity_animation(
    data,
    baseline_weights,
):
    grid = np.linspace(0.0, 0.65, 55)
    sensitivity = one_at_a_time_weight_sensitivity(
        data.matrix,
        data.criterion_types,
        baseline_weights,
        criterion_index=0,
        grid=grid,
    )
    fig, ax = plt.subplots(figsize=(10.0, 6.0))

    def update(frame_index):
        ax.clear()
        row = sensitivity["rows"][frame_index]
        ranking = np.argsort(-row["scores"])
        labels = [data.names[index] for index in ranking]
        values = row["scores"][ranking]
        ax.barh(labels[::-1], values[::-1])
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Weighted-sum score")
        ax.set_title(
            f"Throughput weight = {row['selected_weight']:.2f} | winner: {data.names[row['winner']]}"
        )
        ax.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()
        return []

    animation = FuncAnimation(
        fig,
        update,
        frames=len(grid),
        interval=120,
        blit=False,
        repeat=True,
    )
    animation.save(
        ANI / "weight_sensitivity_rank_changes.gif",
        writer=PillowWriter(fps=8),
        dpi=84,
    )
    plt.close(fig)


def runtime_study(data, weights):
    functions = {
        "Weighted Sum": lambda: weighted_sum(
            data.matrix,
            weights,
            data.criterion_types,
        ),
        "TOPSIS": lambda: topsis(
            data.matrix,
            weights,
            data.criterion_types,
        ),
        "VIKOR": lambda: vikor(
            data.matrix,
            weights,
            data.criterion_types,
        ),
        "PROMETHEE II": lambda: promethee_ii(
            data.matrix,
            weights,
            data.criterion_types,
        ),
        "ELECTRE outranking": lambda: electre_outranking(
            data.matrix,
            weights,
            data.criterion_types,
        ),
    }
    return pd.DataFrame([
        {
            "method": name,
            **benchmark(function, repetitions=20),
        }
        for name, function in functions.items()
    ])


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    ANI.mkdir(parents=True, exist_ok=True)
    MET.mkdir(parents=True, exist_ok=True)

    save_map()
    consequence_table, data, minmax = (
        consequence_normalization_study()
    )
    weight_table, consistency, pairwise, ahp = (
        ahp_weight_study(data, minmax)
    )
    value_table, substitution_table, marginal, value_ranking = (
        value_and_substitution_study(data, ahp)
    )
    ranking_table, agreement_table, methods = (
        ranking_method_study(data, ahp, marginal)
    )
    (
        pareto_table,
        selected_designs,
        designs,
        feasible_indices,
        pareto_global_indices,
    ) = pareto_and_integrated_optimization_study(
        ahp["weights"]
    )
    outranking_table, electre, classification = (
        outranking_reference_study(
            data,
            ahp,
            minmax,
        )
    )
    (
        robustness_table,
        sensitivity_table,
        reversal_table,
        acceptability,
    ) = robustness_study(
        data,
        ahp,
        methods,
    )
    (
        integrated_table,
        integrated_methods,
        representative_names,
        representative_matrix,
        integrated_choice,
    ) = integrated_final_decision(
        designs,
        feasible_indices,
        pareto_global_indices,
        ahp["weights"],
    )
    runtime = runtime_study(
        data,
        ahp["weights"],
    )
    save_weight_sensitivity_animation(
        data,
        ahp["weights"],
    )

    outputs = {
        "consequences_and_normalization.csv": consequence_table,
        "criteria_weights.csv": weight_table,
        "ahp_consistency_sensitivity.csv": consistency,
        "marginal_and_additive_values.csv": value_table,
        "substitution_coefficients.csv": substitution_table,
        "mcda_rankings.csv": ranking_table,
        "ranking_agreement.csv": agreement_table,
        "pareto_designs.csv": pareto_table,
        "selected_optimization_designs.csv": selected_designs,
        "outranking_and_reference_classification.csv": outranking_table,
        "rank_acceptability.csv": robustness_table,
        "weight_sensitivity.csv": sensitivity_table,
        "rank_reversal_checks.csv": reversal_table,
        "integrated_representative_designs.csv": integrated_table,
        "integrated_method_winners.csv": integrated_methods,
        "runtime_benchmark.csv": runtime,
    }
    for filename, table in outputs.items():
        table.to_csv(
            MET / filename,
            index=False,
        )

    weighted_winner = methods["Weighted Sum"]["ranking"][0]
    topsis_winner = methods["TOPSIS"]["ranking"][0]
    robust_winner = int(
        np.argmax(acceptability["winning_probability"])
    )
    integrated_selected = integrated_table[
        integrated_table["selected_integrated"]
    ].iloc[0]

    summary = {
        "series": "Computational Methods in Automation",
        "phase": 10,
        "topic": (
            "Multi-criteria decision analysis and integrated optimization"
        ),
        "ahp": {
            "weights": ahp["weights"].tolist(),
            "consistency_ratio": ahp["consistency_ratio"],
            "consistent": ahp["consistent"],
        },
        "baseline_winners": {
            "weighted_sum": data.names[int(weighted_winner)],
            "topsis": data.names[int(topsis_winner)],
            "robust_rank_acceptability": data.names[
                robust_winner
            ],
        },
        "pareto_design_count": int(
            len(pareto_global_indices)
        ),
        "feasible_design_count": int(
            len(feasible_indices)
        ),
        "integrated_choice": integrated_selected.to_dict(),
        "important_notes": [
            "Multi-criteria decision analysis separates consequences from preferences instead of hiding all tradeoffs in one unexamined score.",
            "Benefit and cost criteria must be oriented consistently before aggregation.",
            "Normalization changes scale and can change rankings, so the selected rule must be justified.",
            "Preference weights represent tradeoff importance, not the raw physical magnitude of a criterion.",
            "AHP derives weights from reciprocal pairwise comparisons and reports a consistency ratio.",
            "Entropy weights describe data dispersion and are not a substitute for stakeholder preferences.",
            "Marginal value functions model the consequence of performance changes and can represent diminishing or increasing value.",
            "Substitution coefficients express local compensation rates between criteria under an additive model.",
            "Additive aggregation assumes preferential independence and allows compensation among criteria.",
            "TOPSIS rewards closeness to an ideal and distance from an anti-ideal reference point.",
            "VIKOR balances group utility and worst-criterion regret.",
            "PROMETHEE uses pairwise preference flows, while ELECTRE-style outranking can preserve incomparability and veto effects.",
            "Reference profiles classify alternatives relative to aspiration or performance categories.",
            "Pareto dominance removes alternatives that are no better in any criterion and worse in at least one.",
            "Weighted-sum optimization can miss non-supported Pareto points in nonconvex objective spaces.",
            "The epsilon-constraint method optimizes one objective while imposing explicit limits on others.",
            "Weight sensitivity reveals thresholds at which the preferred alternative changes.",
            "Rank acceptability estimates how often each alternative obtains each rank under uncertain weights.",
            "Rank reversal checks whether removing an alternative changes the relative order of the remaining alternatives.",
            "A defensible automation decision reports assumptions, preference structure, method agreement, sensitivity, feasibility, and robust alternatives.",
            "All alternatives, consequences, and automation designs in this repository are synthetic educational demonstrations.",
        ],
    }
    (MET / "experiment_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    if not ahp["consistent"]:
        raise RuntimeError("AHP judgments are inconsistent")
    if len(feasible_indices) < 50:
        raise RuntimeError("Too few feasible automation designs")
    if len(pareto_global_indices) < 3:
        raise RuntimeError("Pareto frontier is unexpectedly small")
    if not bool(
        selected_designs["constraint_violation"].le(1e-10).all()
    ):
        raise RuntimeError("Selected optimization design is infeasible")
    if integrated_table["selected_integrated"].sum() != 1:
        raise RuntimeError("Integrated decision must select exactly one design")
    if robustness_table["winning_probability"].sum() < 0.999:
        raise RuntimeError("Rank acceptability probabilities are invalid")
    if winner_margin(
        methods["Weighted Sum"]["scores"]
    ) <= 0.0:
        raise RuntimeError("Weighted-sum winner is not unique")

    print(
        "Multi-criteria decision analysis and integrated optimization completed successfully."
    )


if __name__ == "__main__":
    main()
