<div align="center">

# Multi-Criteria Decision Analysis and Integrated Optimization

### AHP · Value Functions · Substitution · TOPSIS · VIKOR · PROMETHEE · ELECTRE · Pareto · Robustness

**Computational Methods in Automation — Phase 10**

</div>

---

## Project Objective

This repository integrates optimization and decision analysis for automation designs with conflicting technical, economic, safety, energy, and operational criteria.

```text
alternatives and consequences
→
preference structure
→
normalization and value modeling
→
weights and tradeoffs
→
ranking, outranking, and Pareto analysis
→
sensitivity and robustness
→
defensible automation decision
```

The project includes:

- Consequence matrices with benefit and cost criteria.
- Min–max, vector, and target normalization.
- Ideal, nadir, aspiration, reservation, and reference points.
- Linear, exponential, and piecewise-linear marginal value functions.
- Additive value modeling and substitution coefficients.
- Direct, swing, entropy, and AHP weighting.
- AHP consistency-ratio analysis.
- Weighted Sum, TOPSIS, VIKOR, PROMETHEE II, and ELECTRE-style outranking.
- Reference-profile classification.
- Pareto dominance, crowding distance, weighted-sum selection, knee points, and epsilon constraints.
- Weight sensitivity, rank reversal, Dirichlet weight uncertainty, rank acceptability, and expected rank.
- Integrated feasible automation-design generation, Pareto filtering, method consensus, and robust final selection.
- Nine figures, one GIF, CSV results, JSON summary, tests, Arabic notes, and exactly 60 questions with answers.

> All alternatives, preferences, consequences, and automation designs are synthetic educational demonstrations. Real decisions require stakeholder elicitation, validated data, uncertainty treatment, safety review, and domain-specific approval.

---

# 1. Multi-Criteria Decision Analysis

MCDA structures decisions involving several conflicting evaluation criteria.

# 2. Alternative

An alternative is one candidate action, design, policy, or system.

# 3. Criterion

A criterion measures one consequence dimension used for comparison.

# 4. Consequence Matrix

A consequence matrix stores alternative performance across criteria.

# 5. Benefit Criterion

A benefit criterion is preferred when its value increases.

# 6. Cost Criterion

A cost criterion is preferred when its value decreases.

# 7. Preference Structure

A preference structure defines indifference, preference, incomparability, and tradeoffs.

# 8. Indifference

Indifference means the decision maker considers two alternatives equivalent.

# 9. Strict Preference

Strict preference means one alternative is clearly favored.

# 10. Incomparability

Incomparability means evidence is insufficient to order two alternatives.

# 11. Normalization

Normalization converts criteria to comparable scales.

# 12. Min–Max Normalization

Min–max normalization maps consequences to a bounded interval.

# 13. Vector Normalization

Vector normalization divides each criterion by its Euclidean norm.

# 14. Target Normalization

Target normalization rewards closeness to a desired reference value.

# 15. Ideal Point

The ideal point contains the best consequence on every criterion.

# 16. Nadir Point

The nadir point contains the worst relevant consequence on every criterion.

# 17. Reference Point

A reference point represents aspiration, reservation, or comparison levels.

# 18. Aspiration Level

An aspiration level describes a desired performance threshold.

# 19. Reservation Level

A reservation level describes the minimum acceptable performance.

# 20. Marginal Value Function

A marginal value function maps one criterion consequence to preference value.

# 21. Linear Value Function

A linear value function assumes constant marginal value.

# 22. Piecewise-Linear Value Function

A piecewise-linear value function represents changing marginal importance.

# 23. Exponential Value Function

An exponential value function models convex or concave preference curvature.

# 24. Additive Value Model

An additive value model sums weighted marginal values.

# 25. Preferential Independence

Preferential independence supports separable additive aggregation.

# 26. Weight

A weight quantifies tradeoff importance after criterion scaling and value modeling.

# 27. Direct Weighting

Direct weighting assigns numerical importance scores.

# 28. Swing Weighting

Swing weighting compares the value of moving each criterion from worst to best.

# 29. Pairwise Comparison

A pairwise comparison judges the relative importance of two criteria.

# 30. AHP

The Analytic Hierarchy Process derives weights from reciprocal pairwise comparisons.

# 31. Consistency Ratio

The AHP consistency ratio checks coherence of pairwise judgments.

# 32. Entropy Weight

An entropy weight reflects data dispersion rather than stakeholder preference.

# 33. Substitution Coefficient

A substitution coefficient expresses local compensation between two criteria.

# 34. Weighted Sum

Weighted sum ranks alternatives using an additive normalized score.

# 35. Compensatory Method

A compensatory method allows strength on one criterion to offset weakness on another.

# 36. TOPSIS

TOPSIS rewards closeness to an ideal and distance from an anti-ideal.

# 37. VIKOR

VIKOR balances aggregate utility and worst-criterion regret.

# 38. PROMETHEE

PROMETHEE ranks alternatives through pairwise preference flows.

# 39. Positive Flow

Positive flow measures how strongly an alternative outranks others.

# 40. Negative Flow

Negative flow measures how strongly others outrank an alternative.

# 41. Net Flow

Net flow is positive flow minus negative flow.

# 42. ELECTRE

ELECTRE uses concordance, discordance, and possible veto effects.

# 43. Concordance

Concordance measures criterion support for an outranking statement.

# 44. Discordance

Discordance measures opposition to an outranking statement.

# 45. Veto Threshold

A veto threshold blocks outranking when one disadvantage is unacceptable.

# 46. Reference Profile

A reference profile defines a boundary between performance categories.

# 47. Pareto Dominance

An alternative dominates another when it is no worse everywhere and better somewhere.

# 48. Pareto Frontier

The Pareto frontier contains non-dominated alternatives.

# 49. Supported Pareto Point

A supported Pareto point can be selected by a weighted-sum scalarization.

# 50. Epsilon-Constraint Method

The epsilon-constraint method optimizes one objective while bounding others.

# 51. Knee Point

A knee point represents a region of strong tradeoff compromise.

# 52. Crowding Distance

Crowding distance measures local sparsity on a Pareto frontier.

# 53. Sensitivity Analysis

Sensitivity analysis studies decision changes under modified assumptions.

# 54. Weight Sensitivity

Weight sensitivity identifies preference thresholds that change ranking.

# 55. Rank Reversal

Rank reversal occurs when adding or removing alternatives changes relative order.

# 56. Robustness Analysis

Robustness analysis evaluates stability across uncertain inputs and preferences.

# 57. Rank Acceptability

Rank acceptability estimates probabilities of each rank under uncertain weights.

# 58. Expected Rank

Expected rank averages an alternative's rank over uncertainty scenarios.

# 59. Integrated Optimization

Integrated optimization combines feasibility, Pareto search, and MCDA selection.

# 60. Main Lesson

A defensible decision connects consequences, preferences, tradeoffs, sensitivity, and operational validation.

---

# Generated Results

<p align="center"><img src="./results/figures/01_mcda_integrated_optimization_map.png" width="980"></p>
<p align="center"><img src="./results/figures/02_consequences_and_normalization.png" width="950"></p>
<p align="center"><img src="./results/figures/03_ahp_weights_and_consistency.png" width="950"></p>
<p align="center"><img src="./results/figures/04_value_functions_and_substitution.png" width="950"></p>
<p align="center"><img src="./results/figures/05_mcda_ranking_methods.png" width="950"></p>
<p align="center"><img src="./results/figures/06_pareto_and_integrated_optimization.png" width="950"></p>
<p align="center"><img src="./results/figures/07_outranking_and_reference_profiles.png" width="950"></p>
<p align="center"><img src="./results/figures/08_sensitivity_and_rank_robustness.png" width="950"></p>
<p align="center"><img src="./results/figures/09_integrated_automation_decision.png" width="950"></p>
<p align="center"><img src="./results/animations/weight_sensitivity_rank_changes.gif" width="900"></p>

---

# Project Structure

```text
python-multi-criteria-decision-analysis-and-integrated-optimization/
├── README.md
├── requirements.txt
├── run.py
├── src/
│   ├── mcda/
│   │   ├── normalization.py
│   │   ├── weights.py
│   │   ├── value_models.py
│   │   ├── methods.py
│   │   ├── pareto.py
│   │   └── robustness.py
│   ├── problems/automation_decision.py
│   └── analysis/metrics.py
├── experiments/multi_criteria_decision_analysis.py
├── tests/test_mcda_integrated_optimization.py
├── results/
└── docs/exam_notes_ar.md
```

---

# Installation and Run

```bash
git clone https://github.com/suleiman994/Python-Multi-Criteria-Decision-Analysis-and-Integrated-Optimization.git
cd Python-Multi-Criteria-Decision-Analysis-and-Integrated-Optimization
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 run.py
pytest -q
```

---

# Questions and Answers

## 1. What is MCDA?

**Answer:** A structured approach for decisions with multiple conflicting criteria.

## 2. What is an alternative?

**Answer:** A candidate action or design.

## 3. What is a criterion?

**Answer:** A dimension used to evaluate consequences.

## 4. What is a consequence matrix?

**Answer:** A table of alternative performance by criterion.

## 5. What is a benefit criterion?

**Answer:** A criterion where larger is preferred.

## 6. What is a cost criterion?

**Answer:** A criterion where smaller is preferred.

## 7. What is a preference structure?

**Answer:** Rules defining preference, indifference, and incomparability.

## 8. What is indifference?

**Answer:** The decision maker treats two alternatives as equivalent.

## 9. What is strict preference?

**Answer:** One alternative is clearly favored.

## 10. What is incomparability?

**Answer:** The alternatives cannot be reliably ordered.

## 11. Why normalize criteria?

**Answer:** To place different scales into a comparable representation.

## 12. What is min–max normalization?

**Answer:** Mapping values between criterion-specific best and worst levels.

## 13. What is vector normalization?

**Answer:** Dividing criterion values by their Euclidean norm.

## 14. What is target normalization?

**Answer:** Scoring closeness to a desired target.

## 15. What is an ideal point?

**Answer:** The best consequence on every criterion.

## 16. What is a nadir point?

**Answer:** The worst relevant consequence on every criterion.

## 17. What is a reference point?

**Answer:** An aspiration, reservation, or comparison vector.

## 18. What is an aspiration level?

**Answer:** A desired performance threshold.

## 19. What is a reservation level?

**Answer:** A minimum acceptable threshold.

## 20. What is a marginal value function?

**Answer:** A mapping from consequence to preference value.

## 21. What is a linear value function?

**Answer:** A constant marginal-value model.

## 22. Why use piecewise-linear value?

**Answer:** To model changing value across consequence ranges.

## 23. What does an exponential value function model?

**Answer:** Convex or concave preference curvature.

## 24. What is an additive value model?

**Answer:** A weighted sum of marginal values.

## 25. What assumption supports additive aggregation?

**Answer:** Preferential independence.

## 26. What does a criterion weight represent?

**Answer:** Tradeoff importance after scale and value definition.

## 27. What is direct weighting?

**Answer:** Assigning importance scores directly.

## 28. What is swing weighting?

**Answer:** Valuing each criterion's worst-to-best improvement.

## 29. What is a pairwise comparison?

**Answer:** A judgment between two criteria.

## 30. What is AHP?

**Answer:** A method deriving weights from reciprocal comparisons.

## 31. What is the AHP consistency ratio?

**Answer:** A measure of pairwise judgment coherence.

## 32. What is an entropy weight?

**Answer:** A weight based on data dispersion.

## 33. What is a substitution coefficient?

**Answer:** The local compensation rate between criteria.

## 34. What is weighted sum?

**Answer:** Additive aggregation of normalized criterion values.

## 35. What is a compensatory method?

**Answer:** A method allowing tradeoffs across criteria.

## 36. What is TOPSIS?

**Answer:** Ranking by ideal and anti-ideal distances.

## 37. What is VIKOR?

**Answer:** A compromise method balancing utility and regret.

## 38. What is PROMETHEE?

**Answer:** An outranking method based on pairwise preference flows.

## 39. What is positive flow?

**Answer:** How strongly an alternative outranks others.

## 40. What is negative flow?

**Answer:** How strongly others outrank the alternative.

## 41. What is net flow?

**Answer:** Positive flow minus negative flow.

## 42. What is ELECTRE?

**Answer:** An outranking family using concordance and discordance.

## 43. What is concordance?

**Answer:** Support for an outranking relation.

## 44. What is discordance?

**Answer:** Opposition to an outranking relation.

## 45. What is a veto threshold?

**Answer:** A disadvantage large enough to block outranking.

## 46. What is a reference profile?

**Answer:** A category-boundary performance vector.

## 47. What is Pareto dominance?

**Answer:** No worse on every objective and better on at least one.

## 48. What is a Pareto frontier?

**Answer:** The set of non-dominated alternatives.

## 49. What is a supported Pareto point?

**Answer:** A Pareto point reachable by weighted sum.

## 50. What is the epsilon-constraint method?

**Answer:** Optimize one objective while constraining the rest.

## 51. What is a knee point?

**Answer:** A compromise region with strong tradeoff curvature.

## 52. What is crowding distance?

**Answer:** A measure of spacing among Pareto alternatives.

## 53. What is sensitivity analysis?

**Answer:** Testing how decisions change with assumptions.

## 54. What is weight sensitivity?

**Answer:** Studying ranking changes under modified weights.

## 55. What is rank reversal?

**Answer:** Relative ordering changes after adding or removing alternatives.

## 56. What is robustness analysis?

**Answer:** Evaluating stability under uncertainty.

## 57. What is rank acceptability?

**Answer:** Probability of each alternative obtaining each rank.

## 58. What is expected rank?

**Answer:** Average rank across uncertainty scenarios.

## 59. What is integrated optimization?

**Answer:** Combining feasible design search, Pareto filtering, and MCDA.

## 60. What completes this series?

**Answer:** A full workflow from numerical computation to robust multi-criteria automation decisions.

---

# Series Roadmap

- [x] Phase 1: Numerical methods foundations for automation
- [x] Phase 2: Numerical linear algebra for control systems
- [x] Phase 3: Numerical calculus and differential equations
- [x] Phase 4: Approximation, interpolation, and system identification
- [x] Phase 5: Unconstrained static optimization
- [x] Phase 6: Constrained optimization for automation
- [x] Phase 7: Operations research and mathematical programming
- [x] Phase 8: Discrete, combinatorial, and NP-hard optimization
- [x] Phase 9: Metaheuristic and constraint-handling optimization
- [x] Phase 10: Multi-criteria decision analysis and integrated optimization
