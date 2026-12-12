# Affordable-domain elimination before partner search

## Development hypothesis

The existing domain cascade rejects candidates after evaluating their partial domain losses. A separate question is whether a domain can be removed for **every** affordable candidate, before building any candidate-specific domain bound. The proposed test uses a cap on the improvement a single rank-one partner can deliver to the current worst domain. It leaves the acquisition objective, affordable set and downstream replay policy intact. The frozen synthetic comparison uses fresh seeds, the existing cascade, and both dense baselines. All test inputs are synthetic or explicitly development-only. The outer evaluation gate remains closed. [Frozen protocol](../configs/cps_domain_envelope_benchmark.json)

The first alternative considered was a signed partial projection bound. Its core prefix-and-residual argument is already used in exact similarity search. This cycle tested objective-domain elimination instead. The hypothesis fails as a default optimization if it cannot remove domains or adds recurrent overhead on common workloads. A strong negative control is the near-parallel setup, where the current worst domain can change. [Equation-level comparison](EQUATION_LEVEL_COMPARISON.md)

## Derivation

Write the fixed precision as `M = LLᵀ`, and let `z = L⁻¹u`, `t = L⁻¹v`, `S_d = T_d L⁻ᵀ` and `A = I − zzᵀ/(1 + zᵀz)`. The residual after training alone is `r_d = tr(S_d A S_dᵀ)`. For a rank-one partner, define `w = A^{1/2}t`. The exact domain decrement is

```text
Δ_d(t) = wᵀ[A^{1/2} S_dᵀ S_d A^{1/2}]w / (1 + ||w||²).
```

The nonzero eigenvalues of the bracketed matrix coincide with those of `S_d A S_dᵀ`. Since `0 ≺ A ≼ I`, `||w||² ≤ ||t||²`. Over the affordable pool let `B² = max ||t||²` and `η = B²/(1+B²)`. Then `0 ≤ Δ_d(t) ≤ η λ_d`, with `λ_d = λ_max(S_d A S_dᵀ)`. This places every post-pair residual in the interval `[r_d − η λ_d, r_d]`.

Let `a` maximize the training-only domain residual. If `r_e < r_a − ηλ_a`, then for every affordable `t`,

```text
r_e − Δ_e(t) ≤ r_e < r_a − ηλ_a ≤ r_a − Δ_a(t).
```

Therefore dropping `e` preserves each candidate's maximum residual, all objective ties, and the entire minimizer set in exact arithmetic. The implemented margin keeps domains close to the threshold. The bound uses the largest norm among affordable candidates, so it can tighten when a strong partner becomes unaffordable. It also tightens when the anchor's variance is spread across several output directions.

### Tightness, limits, and rank-k scope

For `A=I`, a partner of norm `B` in the leading eigenvector attains the bound. An alternative cap, `η tr(S_d A S_dᵀ)`, follows by replacing the spectral norm with the trace. The spectral cap is strictly tighter if the conditional domain target has rank greater than one and `B > 0`. When two domains have near-equal training residuals and a partner can strongly improve just one of them, either may become worst. Removing domains solely from the training-only ordering would be unsafe. The budget-switch test constructs both regimes.

For a partner matrix `U` of rank at most `k` in prior-whitened coordinates, the decrement is the trace of `A^{1/2} S_dᵀ S_d A^{1/2}` against `P = H(I+H)⁻¹`, where `H=A^{1/2}UUᵀA^{1/2}`. If `||U||op ≤ B`, then `0 ≼ P ≼ ηI` and `rank(P) ≤ k`. In the target covariance eigenbasis the diagonal of `P` has entries at most `η` and sums to at most `kη`. Thus the decrement is bounded by `η` times the sum of the largest `k` eigenvalues of `S_d A S_dᵀ`, padding with zeros as needed. This yields the same elimination proof when the affordable set supplies a valid operator-norm cap. The benchmark tests rank-one partner updates only. Target rank variation changes the output covariance, not the rank of the information update.

The rank-one implementation uses the small matrix `S_a S_aᵀ − (S_a z)(S_a z)ᵀ/(1+zᵀz)` and reuses the normalized-partner scale cache. For output rank `r_a`, the extra query work is `O(N_affordable + p r_a² + r_a³ + D)` with no extra persistent candidate cache. It still scans the affine coupling for the existing cascade. If few domains can be dropped, the additional work can increase total time. The implementation's numerical margin is a safeguard and does not establish a machine-checked floating-point certificate.

A possible approximate mode follows from the same intervals. If an eliminated domain has `r_e ≤ r_a − ηλ_a + ε`, then its post-pair residual is at most the retained-domain maximum plus `ε` for every feasible candidate. The retained maximum also lower-bounds the full maximum. An exact minimizer of the retained objective therefore incurs at most `ε` additive regret on the full objective. This approximate mode was derived and remains unimplemented.

## Prior-art decision

Attia et al. §3.1, Eq. (11) establishes the single projected trace objective. Chamon and Ribeiro bound experimental-design marginal gains using spectral quantities to analyze approximate supermodularity. Anastasiu and Karypis §IV-A use partial dot products and prefix norms to discard candidates. These precedents cover the objective and general ingredients. The distinction under test is a budget-conditioned post-update interval that eliminates an entire domain from a fixed discrete minimax query, without inspecting the domain's cached partner projections during that query. The implementation still constructs the original cache. The limited review supports investigating the mechanism and reporting its measured scope. Priority remains open. [Goal-oriented design](https://arxiv.org/pdf/1802.06517) · [Approximate supermodularity](https://arxiv.org/abs/1711.01501) · [L2AP](https://davidanastasiu.net/pdf/papers/2014-AnastasiuK-ICDE-l2ap.pdf)

## Frozen synthetic evaluation

All **432 queries** matched the exhaustive partner and objective. There were 24 settings with 18 queries each. The table gives one-thread medians at 100,000 candidates. Ranks refer to target factors. Queries use a rank-one information update throughout.

| Scenario | Target rank | Fastest existing time (ms) | With domain elimination (ms) | Query speedup | Six-query speedup including setup | Median domains, spectral / trace cap |
|---|---:|---:|---:|---:|---:|---:|
| Isotropic | 4 | 51.60 | 44.40 | 1.16× | 1.08× | 7 / 8 |
| Isotropic | 16 | 52.89 | 42.18 | 1.25× | 1.10× | 7 / 8 |
| Shared direction | 4 | 32.58 | 26.04 | 1.25× | 1.10× | 4 / 8 |
| Shared direction | 16 | 42.04 | 37.14 | 1.13× | 1.05× | 2 / 8 |
| Separated domains | 4 | 23.85 | 9.10 | 2.62× | 1.30× | 1 / 1 |
| Separated domains | 16 | 23.74 | 8.84 | 2.69× | 1.20× | 1 / 1 |
| Near-parallel | 4 | 64.60 | 115.53 | 0.56× | 0.65× | 3 / 3 |
| Near-parallel | 16 | 79.26 | 155.89 | 0.51× | 0.61× | 3 / 3 |

The fastest comparator is the lower median among full dense, chunked dense and the original partial-domain cascade for each setting. The spectral cap retained two domains where the trace cap retained eight in the rank-16 shared-direction setting. The deliberately separated stress case required only the weaker trace cap, so its larger timing gain measures the value of removing domains, including with a cheaper bound. Dense search won at 100 candidates throughout. No domain was removed in the near-parallel settings, where chunked dense search won. Total query time includes the envelope computation. Setup was shared and includes precomputing all projections. [Frozen evidence](evidence/cps_domain_envelope.json) · [Crossover and ablation figure](../paper/figures/cps_domain_envelope.png)

## Newly fitted OfficeHome geometry

A 33-parameter ridge logistic head was trained from 94 previously purchased clean labels in the existing Art-held-out fold. The positive class was chosen by purchase count, with the lowest index breaking ties, yielding five positives. L-BFGS converged in 18 iterations. The domain target factors came from gradients of predicted probabilities on 626 Clipart, 656 Product and 676 Real World fit examples. The labels of these examples were used only to measure descriptive Brier for the fitted head. The fit data and the pool excluded Art.

Each of three fixed seeds drew 32 disjoint training queries from the remaining pool and supplied 8,920 partner candidates. The cost assignments were simulated. All **96 queries** matched exhaustive search. The rule retained one of three domains and reduced the median count of exact candidate–domain evaluations from 96 to 32. Median latency was **1.56 ms** against **1.77 ms** for the existing cascade and **14.49 ms** for vectorized exhaustive search. The observations come from one fitted head and one development fold. They test the screen in real model geometry and leave the predictive value of selecting pairs unresolved. [OfficeHome evidence](evidence/cps_domain_envelope_officehome.json)

**Decision.** Retain affordable-domain elimination as an explicit option. The measured crossover and the failure of the near-parallel cases argue against replacing the existing default. Preserve the theoretical rank-k and additive-regret analyses as extensions whose implementations remain open.

## Reproduce

```bash
python scripts/benchmark_cps_domain_envelope.py --output runs/cps_domain_envelope.json --summary-output runs/cps_domain_envelope_summary.json
python scripts/benchmark_cps_officehome_geometry.py --workspace checkpoints/officehome_workbench --checkpoint checkpoints/cps_domain_envelope/officehome_binary_head.npz --output runs/cps_domain_envelope_officehome.json
python scripts/plot_cps_domain_envelope.py runs/cps_domain_envelope_summary.json runs/cps_domain_envelope.png
```

Use the pinned environment, the existing verified OfficeHome replay workspace, and the installed benchmark, prototype and experiment dependencies. Keep the trained checkpoint and restored inputs in ignored directories. [Recovery instructions](ARTIFACT_RECOVERY.md#officehome-workbench-label-recovery)
