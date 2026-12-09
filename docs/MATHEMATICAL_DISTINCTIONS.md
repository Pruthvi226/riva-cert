# Complementary annotation design at Phase 0

## Exact overlap with goal-oriented design

Let $M\succ0$ be a fixed local precision for $\phi=(\theta,\eta)$, and let $C=M^{-1}$. With $Q_d\succeq0$ on classifier coordinates, extend it as $W_d=\mathrm{diag}(Q_d,0)$. Block inversion gives $C_{\theta\theta}=J^{-1}$ for the nuisance-adjusted Schur complement $J$. Write $Q_d=P_d^\top P_d$. Then

$$
\operatorname{tr}(Q_d J^{-1})
=\operatorname{tr}(W_d C)
=\operatorname{tr}\!\big([P_d,0] C [P_d,0]^\top\big).
$$

This is exactly the goal-oriented A-optimal criterion for one projection with fixed additive information. Taking the maximum of these traces creates a robust objective over predefined groups of projections. For scalar projections per group, taking the maximum variance has the same minimizers as taking the maximum standard deviation. This puts the scalar case within risk-aware goal-oriented design applied to outcome-independent Gaussian covariance. For vector targets, RIVA-JOINT sums component variances within each group before taking the maximum. This grouping choice does not by itself establish an original method. [Attia et al., Eq. 11](https://arxiv.org/pdf/1802.06517) · [Jakeman et al., Eqs. 11–13 and §5.1](https://arxiv.org/html/2609.08023v1)

## Exact interaction for two rank-one actions

Assume the two actions add deterministic local precision updates $uu^\top$ and $vv^\top$ at the same parameter value. For one domain let $W=W_d$ and define

$$
\begin{aligned}
\alpha &= 1+u^\top Cu,&
\beta &=1+v^\top Cv,&
\gamma&=u^\top Cv,\\
a&=(Cu)^\top W(Cu),&
b&=(Cv)^\top W(Cv),&
c&=(Cu)^\top W(Cv).
\end{aligned}
$$

Woodbury applied to $U=[u,v]$ gives $C-C_{\{u,v\}}=CU(I+U^\top CU)^{-1}U^\top C$. The two-by-two matrix $I+U^\top CU$ is positive definite. Its determinant is $\alpha\beta-\gamma^2>0$. Multiplication and the trace identity give the joint reduction $(\beta a+\alpha b-2\gamma c)/(\alpha\beta-\gamma^2)$. The individual reductions are $a/\alpha$ and $b/\beta$. Therefore the conditional interaction in trace reduction is

$$
\Delta_d(u,v)
=\frac{\gamma^2(a/\alpha+b/\beta)-2\gamma c}{\alpha\beta-\gamma^2}.
$$

- When $W^{1/2}Cv=0$, the second action has zero first-purchase value in the target trace, so $b=c=0$. The pair has strictly positive interaction exactly when $a>0$ and $\gamma\ne0$. A nuisance-only measurement $v_\theta=0$ can already change predictions when the current covariance couples classifier and rater coordinates. Test $W^{1/2}Cv=0$ explicitly.
- For an already fixed training query and calibration actions satisfying that zero-value condition in every domain, the joint reduction in domain $d$ is $a_d/(\alpha-\gamma^2/\beta)$. Thus maximizing $\gamma^2/\beta$ among affordable calibration actions minimizes every domain's residual trace and the maximum of the traces. A candidate retrieval query ranks vectors $C^{1/2}v/\sqrt{\beta}$ by absolute inner product with $C^{1/2}u$. Exact retrieval yields the best partner in this restricted class. Approximate retrieval can be measured against exhaustive partners at the same cost. Who supplied each vote does not imply zero coupling between actions if $C$ is dense.
- A nonzero pair interaction in one group can leave the maximum unchanged. With $M=I_3$, targeting coordinate 1 in domain 1 and coordinate 2 in domain 2, use $u=(1,0,1)$ and $v=(0,0,1)$. Domain 1 improves from $2/3$ to $3/5$ after calibration. Domain 2 stays at $1$. With $u=v=(1,0)$, $M=I_2$ and $W=\mathrm{diag}(1,0)$, the interaction is $-1/3$, an example of redundant measurement directions.

For the brief's identity-precision example, the baseline, training-only, calibration-only and pair traces are $1,2/3,1,3/5$, respectively. The conditional calibration interaction is $1/15$. The existing exact subset check gives $26/43$ residual variance for the best feasible pair and $20/27$ for myopic greedy selection in a separate three-action example. The equation checks use fixed matrices and verify the pair formula against direct covariance solves, including both signs and an unchanged worst group. [Phase 0 checks](../tests/test_phase0_design_equivalence.py) · [Exact subset check](../scripts/run_complementarity_check.py)

## What would have to hold in a replay

For a binary vote with $0<q<1$, $I=\nabla q\nabla q^\top/[q(1-q)]$ is rank one at the evaluation point. In a shared-latent-class item, a repeat vote uses $q(\mathrm{vote}\mid x,\mathrm{previous\ votes})$. For two future votes on that item, the expected information for the second vote must be averaged over the first under the joint law. The fixed additive two-action identity therefore applies directly only to conditionally independent observations on distinct items, or to separately justified additive updates. A reference vote may update the classifier directly and may lose the zero-value property above.

Suppose a labeled reference action is for an item with a hidden class. Its expected information must use the allowed predictive class probabilities before purchase. A referee label purchased for an already known true class is a distinct calibration design. In either case, full-rank transitions, informative overlap or observed reference support, and class alignment are substantive assumptions. A ridge term can make a local matrix invertible without making the observation law identifiable. [Identifiability evidence](NOVELTY_MATRIX.md)

Reduction of predictive dispersion is a surrogate. For example, a classification decision remains unchanged when all supported parameter values favor the same class even if an annotation reduces its predictive variance. Report the association with realized patient-macro Brier change using real updates at common budget. The pair identity and partner ordering narrow a candidate computational question inside established design. Empirical benefit and priority remain open. [Phase 0 decision package](NOVELTY_VERIFICATION.md)
