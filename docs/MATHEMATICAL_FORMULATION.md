# Mathematical formulation

For a fixed evidence state S, acquisition action a=(item, channel, repetition) with cost c(a)>0, and possible observation j, use the conditional probability p_a(j)=Σ_y q_y T_a(y,j), where q conditions on the item's previously purchased labels. With conditionally independent observations, this posterior is proportional to the predictive class prior times the product of observed transition probabilities. Misspecified channels and dependent votes require their own controls.

Let U(S,a,j) be the same defined update used on deployment of a purchased label. The point acquisition gain is F(S) − E_j F(U(S,a,j)), with F = (1−λ) mean-domain bounded risk + λ worst-domain bounded risk. This is generalized EER, including under variable costs when dividing gains by c(a). The outcome switch comparison is max-after-outcome versus max-of-mean.

The certified policy scores the simultaneous branchwise lower gains using the worst expected gain over an L1 ball intersected with the simplex, and optionally selects the positive feasible ratio with maximum lower gain per cost. Return no purchase if all feasible lower gains are nonpositive. It is a one-step policy. Costs for initial train labels, calibration and audits must be accounted for separately before comparisons.

The controlled experiment uses sampled bounded cluster loss matrices and known equal branch probabilities, independently of any training or held-out labels. See PROOFS.md for the concentration statement. Approximate classifier refits, an isolated oracle, actual audit shards and channel coverage remain pending.

The implemented convex reference is the protocol's named fixed-soft-label ablation. It uses an L2-regularized sum of cross-entropy with fixed soft targets and refits each branch numerically to a gradient tolerance. New labels append a target, and repeats replace the existing target with the posterior after that hypothetical observation. The posterior is supplied by the caller. The full item-level noisy marginal likelihood and scalable inverse-Hessian updates are pending.
