# When information reduction predicts Brier improvement

Let `p_d` be a current binary forecast on domain `d`, `p_d+Δ_{a,z,d}` the refitted forecast after action `a` and observation `z`, and `m_d(x)` the conditional probability of label 1. The expectation is over the domain's input distribution with its specified unit weighting. The same formula applies to a fixed labeled development cohort by replacing `m_d` with its observed binary labels. Exact expansion gives

```text
R_d(p) = E_d[m_d(1−m_d)] + E_d[(p−m_d)^2]
R_d(p) − R_d(p+Δ) = E_d[2(m_d−p)Δ] − E_d[Δ²].
```

The first risk term is irreducible conditional label uncertainty. The error of a refitted estimate relative to (m_d) includes bias and training-sample variability. For a random trained predictor, taking an additional expectation yields squared bias plus estimation variance. An uncertainty proxy can decrease while the signed alignment term fails to offset the squared movement. In the diagnostic, refit directions and label averaging are treated separately. [Proper-score acquisition](https://papers.neurips.cc/paper_files/paper/2021/file/5a7b238ba0f6502e5d6be14424b20ded-Paper.pdf)

## A case in which variance is the exact Bayes objective

For Bayesian squared prediction loss, the posterior predictive mean minimizes conditional expected loss. Conditional total variance implies that the expected gain from observing (Z_a) is

```text
Var(Y | D) − E[Var(Y | D,Z_a) | D] = Var(E[Y | D,Z_a] | D).
```

In a correctly specified linear-Gaussian model with known noise, linear prediction at fixed targets, and the posterior mean as the decision after each observation, this is exactly the weighted posterior covariance-trace reduction. The observation values do not affect the posterior covariance in that case. Domainwise covariance reductions therefore preserve the mean-risk ranking. They also preserve the worst-risk ranking if the score includes the correct baseline domain risks, including fixed irreducible variances, and the future conditional domain risk values are deterministic given the action. This theorem concerns Bayesian averages. It gives no general ordering for realized predictions from a regularized classifier or for an imperfectly specified label channel. [Goal-oriented design](https://arxiv.org/pdf/1802.06517) · [Bayesian predictive acquisition](https://proceedings.mlr.press/v206/bickfordsmith23a.html)

## A refit that reverses the ordering

Take a one-parameter binary logistic head with ridge penalty and no intercept. Let the population response at input (x=1) be Bernoulli with mean (1/2). The current coefficient is zero and its forecast is Bayes optimal for that distribution. Candidate (a) provides a new Bernoulli observation at (x=1), while (b) provides one at (x=0). For (a), the single-observation fitted coefficient is nonzero for either possible label, because the derivative of its penalized objective at zero is (1/2-y). For (b), every outcome leaves the coefficient zero. Candidate (a) has a strictly positive Fisher information gain at the prediction point and (b) has none. The true distributional Brier risk increases by ((p_{a,z}-1/2)^2) for either response to (a), while (b) leaves risk unchanged. The reversal concerns predictive risk of a point refit under a fixed population, with no requirement of model misspecification or domain shift.

Re-estimating a target gradient can also conceal harm. With a scalar logistic forecast, the delta-method variance at fixed parameter covariance is proportional to `[p(1−p)]²`. If the true conditional probability and initial forecast both equal 0.60, moving the forecast to 0.99 changes the derivative from 0.24 to 0.0099 while increasing population Brier by 0.1521. This separates gradient contraction from predictive improvement and explains why recomputing gradients is an empirical correction rather than a guarantee.

## Ranking stability with a switching penalty

Write `h_d = max_j R_j(p) − R_d(p)`. Let `g_{a,z,d}` be the exact domain Brier gain in a response branch and `i_{a,d}` the information surrogate on the same scale. The actual expected worst-group gain is

```text
G(a) = E_z[min_d (h_d + g_a,z,d)].
I(a) = min_d (h_d + i_a,d).
J(a) = min_d (h_d + E_z g_a,z,d) − E_z[min_d (h_d + g_a,z,d)] ≥ 0.
```

The inequality follows from concavity of the minimum. The 1-Lipschitz property of the minimum in the maximum norm gives
`|I(a)-G(a)|≤max_d |i_{a,d}-E_z g_{a,z,d}|+J(a)`. If the surrogate score gap between two actions exceeds the sum of their two error bounds, the ordering is preserved. If one fixed domain minimizes (h_d+g_{a,z,d}) almost surely then (J(a)=0). A finite observed worst-domain switch is compatible with a small expected penalty. Score correlation, realized regret and switching therefore answer separate questions. The identities specialize ordinary Bayesian prediction and Jensen arguments. The project contribution is their use to explain measured RIVA refit behavior, rather than priority for the identities themselves.

## Paid correction and its interpretation

For a candidate forecast (s) and an outcome-blind probability (q), define

```text
estimated risk = average over scoring features of s²+(1−2s)q
               + average over paid scoring labels of (1−2s)(Y−q).
```

Scoring labels are sampled by choosing an evaluation unit uniformly within each scoring domain, then one example uniformly within that unit. For fixed (s,q) independent of the sampled labels and draw, the second term estimates exactly the label-dependent residual under the same unit weighting. This is prediction-powered risk correction for Brier loss. The robust score averages the worst corrected domain risk after each exact refit. It can still be biased after taking a maximum or selecting an action. The same priced scoring sample is reused within a trajectory, so the fixed-model argument supplies neither an adaptive confidence guarantee nor a claim of unbiased selected performance. Test effects come exclusively from the separate outcome cohort. [Prediction-powered inference](https://arxiv.org/abs/2301.09633) · [Active testing](https://proceedings.mlr.press/v139/kossen21a.html)
