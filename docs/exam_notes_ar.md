# ملخص عربي — Multi-Criteria Decision Analysis

## الفكرة الأساسية

```text
alternative
→ consequences
→ preferences
→ ranking
→ sensitivity
→ robust decision
```

## Benefit and Cost

```text
benefit:
larger is better
```

```text
cost:
smaller is better
```

## Normalization

المعايير ممكن تكون بوحدات مختلفة:

```text
throughput
energy
cost
safety
accuracy
```

عشان نجمعهم لازم نعمل normalization بشكل واضح ومبرر.

## Value Function

```text
physical consequence
→ preference value
```

مش شرط الزيادة تكون قيمتها ثابتة بكل المنطقة.

## Weights

الـ weight ما بتعني حجم الرقم الأصلي.

هي بتعني:

```text
tradeoff importance
after normalization and value modeling
```

## AHP

```text
pairwise comparisons
→ weights
→ consistency ratio
```

إذا consistency ratio عالية، الأحكام متناقضة.

## Substitution Coefficient

```text
كم خسارة بمعيار
ممكن نعوضها بتحسن بمعيار ثاني
```

## Ranking Methods

```text
Weighted Sum:
full compensation
```

```text
TOPSIS:
close to ideal
far from anti-ideal
```

```text
VIKOR:
utility + regret
```

```text
PROMETHEE / ELECTRE:
pairwise outranking
```

## Pareto Frontier

```text
non-dominated alternatives
```

ما في design واحدة أحسن بكل المعايير.

## Epsilon Constraint

```text
optimize one objective
subject to limits on the others
```

## Robustness

لازم نفحص:

```text
weight sensitivity
rank reversal
rank acceptability
expected rank
method agreement
```

## أهم نقطة

```text
One ranking
is not enough
for a defensible decision.
```

القرار القوي لازم يوضح:

```text
data
preferences
tradeoffs
feasibility
sensitivity
robust alternatives
```

الشرح الكامل و60 سؤال مع الإجابات موجودة داخل README.
