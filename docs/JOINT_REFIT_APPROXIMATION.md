# Joint Newton refit approximation

Let $H$ be the opening penalized evidence Hessian at an approximately stationary fit. Let $U$ stack the two observation feature rows. For branch $(r,s)$, $g$ and $C$ are the likelihood logit gradient vector and diagonal curvature matrix. The local two-observation system is $(H+U^\top C U)\Delta=-U^\top g$. Write $G=UH^{-1}U^\top$ and solve $(I+C G)w=g$. Substituting $\Delta=-H^{-1}U^\top w$ gives the equation directly, including when a branch curvature vanishes. Signed curvature is allowed. With positive definite $H$, the first update is positive definite if $1+C_{11}G_{11}>0$. The determinant lemma and the second rank-one update show that the joint Hessian is positive definite when that first factor and $\det(I+C G)$ are positive. The implementation applies a numerical floor to these tests, damps a poorly conditioned opening Hessian and uses two summed influence updates on unsafe branches. This is a structured use of established low-rank linear algebra. [Implementation](../src/riva_cert/risk/refit_approximation.py) · [Dense clean/noisy numerical checks](../tests/test_refit_approximation.py)

| Cohort | Probability MAE | Interaction-score MAE on scoring role | Newton/exact scoring rank ρ | Newton/expected outcome ρ | Expected top-pair regret | Realized top-pair regret | Newton and exact score paths, wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| CAMELYON17 | .00066 | .000086 | .997 | −.744 | .01245 | .00000 | 1.22 / 11.60 |
| MIDOG25 | .00293 | .000521 | .951 | −.140 | .01133 | .01443 | .56 / 7.26 |
| CIFAR-10N | .00128 | .000066 | .961 | −.175 | .00216 | .00361 | .38 / 6.18 |
| OfficeHome | .00161 | .000077 | .980 | .021 | .00787 | .08593 | .24 / 4.76 |

Exact scores and predictions come from branch refits with the original fitting routine. The interaction error compares corresponding score-role interactions under the Newton and exact plug-in evaluators. Expected and realized regret compare the selected pair with the corresponding outcome oracle. Newton selected a pair within .000152 mean exact scoring loss in each cohort. Adding shared opening and posterior setup gives Newton/exact time ratios of .240, .108, .082 and .080. These are measured paths on the research runner. They provide a speed comparison against exact diagnostic refits. [Wall times, threshold disagreement and branch diagnostics](evidence/pair_complementarity/report.json)

The implementation remains a diagnostic. Neither the numerical fidelity nor the timing result supports the acquisition gate.
