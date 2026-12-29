# RIVA Phase 3: balanced-risk Bayes acquisition (RIVA-BR)

This document specifies the Phase 3 extension to Original RIVA, the mathematical
objective, the computational complexity, the implementation, and the development
evidence used to freeze the method before the confirmatory benchmark.

## 1. Preserved baselines

Original RIVA and every earlier variant remain unchanged in
`scripts/run_riva_pathology.py` and in `configs/riva_pathology.json`. The Phase 3
code is additive:

- `riva_br`: full-pool linearized screening plus exact top-2 branch refits.
- `riva_br_screen`: full-pool linearized screening of the top 32 candidates,
  direct Laplace branch-risk re-scoring, and exact top-4 branch refits.
- `riva_br_screen_nr`: `riva_br_screen` without repeat annotations on already
  observed items.
- `riva_br_cheap`: `riva_br_screen` restricted to the cheap annotation channel.
- `riva_br_probit`, `riva_br_unbal`, `riva_br_short`: earlier ablations retained
  for the record.

`riva_br_cheap` is the frozen Phase 3 method. `riva_br_screen`, `riva_br`,
`riva_br_screen_nr`, `riva_br_probit`, `riva_br_unbal` and `riva_br_short` are
ablations.

## 2. Objective

Let `x_i` be a frozen feature vector (augmented with an intercept) and
`y_i in {0,1}` a binary label observed through channel `c` with confusion matrix
`T_c`, where `T_c[z, y] = P(observed z | true label y)`. Evidence likelihoods
`l_i(y) = prod_j T_{c_j}[z_j, y]` accumulate observations for item `i`. The head
is a ridge-regularized two-class logistic model

`L_n(w) = sum_{i in E} log( sum_y l_i(y) p_w(y | x_i) ) - (lambda/2) ||w||^2`,

with `p_w(y | x_i) = softmax(x_i^T w)_y`. The current fit is the MAP estimate
`w_hat` with Laplace posterior covariance `Sigma = H_0^{-1}`, where `H_0` is the
damped precision at `w_hat`.

For a development domain `d`, the class-balanced Brier risk is

`R_d(w) = 0.5 / n_{d,1} sum_{y_i=1} (p_w(1|x_i) - 1)^2
       + 0.5 / n_{d,0} sum_{y_i=0} (p_w(1|x_i) - 0)^2`,

and the worst-domain surrogate is
`Rho_lambda(w) = (1 - lambda) mean_d R_d(w) + lambda max_d R_d(w)`, with
`lambda = 1` in the locked configuration.

For an action `a = (item i, channel c)` of cost `k_c`, the observation `z` has
predictive probability `q_i(z)` from the current posterior-mean model and the
channel matrix. The Laplace branch approximation adds the rank-one precision
update `H_a = H_0 + g x_i x_i^T` (`g` is the local Fisher curvature for the
observed channel), giving branch covariance and MAP estimate; the branch risk is
`R_d(w_a(z))`. The posterior-integrated Bayes risk reduction is

`EER_BR(a) = Rho_lambda(R(w_hat)) - sum_z q_i(z) Rho_lambda(R(w_a(z)))`.

This is endpoint-aligned through the class-balanced Brier surrogate for balanced
accuracy and worst-domain robust through `Rho_lambda`.

## 3. Algorithm and complexity

1. Fit the robust ridge-logistic head and Laplace precision `H_0` at the current
   evidence set. Cost `O(n_obs d^2)` per refit, vectorized.
2. **Full-pool linearized screen.** For every eligible `(item, channel)` pair,
   compute the closed-form first-order risk change
   `u^T Delta + 0.5 Delta^T H_loss Delta` using the current posterior covariance,
   where `u` and `H_loss` are the gradient/Hessian of `Rho_lambda` with respect
   to the decision margin `delta = w_0 - w_1`. This costs `O(N d^2)` per step and
   does not refit the head.
3. **Direct Laplace branch re-scoring.** Take the top 32 screened candidates,
   evaluate the rank-one Laplace branch posterior risk for each observation
   branch, and rank by the safe cost-ratio selection key
   (`point / cost` when `point > 0`, otherwise `point`). This costs
   `O(32 d^2)` per step.
4. **Exact top-4 branch refits.** For the top 4 actions, run damped Newton
   branch refits on the augmented evidence and evaluate the exact posterior
   Brier risk; select the best action by the same cost-ratio key.

Total per-step cost is one head refit plus `O(N d^2 + K d^2)` screening work,
polynomial in pool size `N`, feature dimension `d` and the fixed
`K = 32` / top-4 constants. Memory is `O((N + n_obs) d)`.

The `riva_br_cheap` variant removes channel-1 (reference) actions from steps 2-4
and therefore never spends 3× budget on reference labels.

## 4. Assumptions, guarantees and limitations

- The Laplace approximation replaces the exact posterior over `w`; it is a local
  second-order approximation and is not guaranteed to be calibrated.
- The class-balanced Brier risk is a smooth surrogate for balanced accuracy, not
  balanced 0-1 error; the probit surrogate explored as an ablation was unstable
  on development pilots.
- The worst-domain `max` is non-smooth; the linearized screen uses a softmax
  weighting to approximate worst-domain gradients.
- The cheap-channel restriction in `riva_br_cheap` is empirically motivated by
  the development pilots and the 3× channel cost ratio. It is not a theoretical
  guarantee: on a setting where reference labels are uniquely informative, a
  cheap-only restriction can lose information.
- No theorem asserts superiority over entropy, BADGE, Active lab or other
  baselines; Phase 3 evaluates the method under the locked benchmark protocol.

## 5. Implementation

- Code: `scripts/run_riva_pathology.py` (`_choose_riva_br`,
  `_posterior_risk_vector`, `_posterior_branch_risk_approx`,
  `_exact_branch_posteriors`).
- Config: `configs/riva_pathology.json` (unchanged Phase 2 methods plus Phase 3
  dispatch).
- Analysis: `scripts/analyze_riva_phase3.py` produces
  `docs/evidence/riva_phase3.json`, `paper/tables/riva_br_aulc.*` and
  `paper/tables/riva_br_contrasts.*`.
- Unit tests: `tests/test_research_splits.py` (Phase 3 analysis helpers,
  method dispatch, and variant parsing).

## 6. Development pilots and freezing

Pilots were run on seed 0 of PCam/DINOv2, PCam/PHIKON, CAMELYON17/DINOv2 and
CAMELYON17/PHIKON. Outer worst balanced-accuracy AULC values are:

| Setting | entropy | active_lab | badge | riva | riva_lap | riva_cbpi | riva_br | riva_br_screen | riva_br_screen_nr | riva_br_cheap |
|---|---|---|---|---|---|---|---|---|---|---|
| pcam/dinov2 | 0.7618 | 0.7618 | 0.7556 | 0.7151 | 0.7487 | 0.7597 | 0.7330 | 0.7528 | 0.7528 | 0.7528 |
| pcam/phikon | 0.7070 | 0.7070 | 0.7289 | 0.7221 | 0.7226 | 0.6810 | — | 0.6606 | 0.6606 | 0.6604 |
| camelyon17/dinov2 | 0.7102 | 0.7102 | 0.6839 | 0.6716 | 0.6877 | 0.7267 | 0.7094 | 0.6719 | 0.6738 | 0.7025 |
| camelyon17/phikon | 0.6219 | 0.6219 | 0.6585 | 0.7271 | 0.6477 | 0.5942 | 0.6164 | 0.6118 | 0.6572 | 0.6996 |

Mean over these four development cells: `riva_br_cheap = 0.7038`,
`riva_br_screen_nr = 0.6861`, `riva_br_screen = 0.6743`. The frozen selection
rule was: choose the RIVA-BR variant with the best development mean and freeze
it before inspecting any confirmatory seed (seeds 1-9). That rule selects
`riva_br_cheap`.

Predefined development criteria: the frozen method must beat the best non-RIVA
baseline on mean outer worst balanced-accuracy AULC across the eight pathology
settings and show a positive pooled paired difference with a 95% confidence
interval excluding zero. Failing these criteria is reported as a negative
result.

## 7. Confirmatory benchmark results

Across the 8 pathology settings × 10 seeds (320 acquisition cells), the frozen
primary `riva_br_cheap` has mean outer worst balanced-accuracy AULC 0.6691
and mean rank 10.375/27, and is at or above the best non-RIVA baseline in
2/8 settings. Pooled paired contrasts: vs Original RIVA +0.0439 (95% CI
[+0.0300, +0.0578], p = 1.69e-08, 60/80 wins), vs RIVA-L +0.0234 (95% CI
[+0.0120, +0.0347], p = 9.97e-05, 54/80 wins), vs RIVA-CBPI +0.0073 (95% CI
[-0.0017, +0.0164], p = 0.112, 41/80 wins), vs Entropy/Active lab -0.0006
(95% CI [-0.0101, +0.0089], p = 0.90, 36/80 wins), vs BADGE +0.0038 (95% CI
[-0.0064, +0.0140], p = 0.46, 43/80 wins). Predictive superiority over the
strongest baselines is therefore not established. `riva_br_cheap` reaches a
mean final unique-item rate of 0.9215 and reference cost share 0.0 (Original
RIVA 0.3312 and 0.3063) with mean wall time 62.0 s (Original RIVA 120.2 s).
DL-MLP confirmation completed all 320 cells (4 variants x 8 settings x 10
seeds): `riva_br_cheap` mean 0.6728, mean rank 5.25/23, at or above the best
baseline in 2/8 settings, vs Entropy/Active lab +0.0084 (95% CI [-0.0005,
+0.0172], p = 0.063, 45/80 wins), vs BADGE +0.0160 (p = 0.00047, 51/80 wins),
vs Original RIVA +0.0553 (p = 1.66e-13, 68/80 wins), vs RIVA-CBPI +0.0084
(p = 0.0468, 46/80 wins). DL-CNN (0 cells) was not run for Phase 3.

See `docs/evidence/riva_phase3.json`, `docs/RIVA_PATHOLOGY_RESULTS.md`,
`paper/tables/riva_br_aulc.*`, `paper/tables/riva_br_contrasts.*`,
`paper/tables/riva_br_action_diagnostics.*` and
`docs/reports/RIVA_PATHOLOGY_FINAL_RESEARCH_REPORT.md` for the complete
measured comparison generated from the final artifacts.
