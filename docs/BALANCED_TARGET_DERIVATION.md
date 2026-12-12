# Class-balanced target curvature and scientific priority

The proposed coefficient is the Fisher curvature of a prior-balanced Bernoulli prediction, integrated under the corresponding class-balanced target distribution. The algebra follows from established prior correction and standard logistic curvature. The specific RIVA application substitutes this target into the existing group-normalized minimax posterior-trace objective and retains the current information from annotation responses. The targeted literature review found no explicit match for that complete construction. This supports describing a differentiated specialization, with research priority and practical benefit still open. [Prior correction](https://doi.org/10.1162/089976602753284446) · [Balanced posterior and logit adjustment](https://arxiv.org/html/2007.07314) · [Existing RIVA implementation](../src/riva_cert/risk/annotation_alignment.py)

## Derivation

Within domain \(d\), write \(g_i\) for the normalized patient or specimen weight of target item \(i\). Let \(p_i=\sigma(x_i^\top\hat\theta)\) be the fitted clean-label probability and \(\pi=\sum_i g_i p_i\) its plug-in prevalence. The working joint target distribution has row mass \(g_i\) and positive conditional probability \(p_i\). Changing its class prior to \(1/2\) while preserving both class-conditional feature distributions gives the adjusted positive probability and row density ratio

\[
D_i=p_i(1-\pi)+(1-p_i)\pi,\qquad
q_i=\frac{p_i(1-\pi)}{D_i}
    =\sigma(x_i^\top\hat\theta-\operatorname{logit}\pi),\qquad
r_i=\frac{D_i}{2\pi(1-\pi)}.
\]

Equivalently, positive and negative loss contributions receive class weights \(1/(2\pi)\) and \(1/[2(1-\pi)]\). Since \(\sum_i g_i p_i=\pi\), the adjusted masses \(g_i r_i\) sum to one and each class has total mass \(1/2\). Keep the target distribution and \(\pi\) fixed at the fitted state. For a perturbed coefficient vector \(\theta\), the predictive logit has the fixed offset \(-\operatorname{logit}\pi\), so its gradient is \(x_i\). The pointwise Hessian of balanced Bernoulli cross-entropy is \(q_i(1-q_i)x_ix_i^\top\). Multiplying by the density ratio gives

\[
r_iq_i(1-q_i)
=\frac{p_i(1-p_i)}{2D_i}
=w_i,\qquad
W_d=\sum_i g_i w_i x_ix_i^\top\succeq0.
\]

More explicitly, the excess balanced log loss at \(\theta\) is \(\sum_i g_i r_i\,\mathrm{KL}(\operatorname{Bern}(q_i)\,\|\,\operatorname{Bern}(\sigma(x_i^\top\theta-\operatorname{logit}\pi)))\). Its first derivative vanishes at \(\hat\theta\). For a centered local parameter perturbation with covariance \(C_S=(M+X(S))^{-1}\), the expected second-order loss is \(\tfrac12\operatorname{tr}(W_d C_S)\). The common factor \(1/2\) does not affect the acquisition decision. This local calculation leaves the annotation likelihood in \(M\) and \(X(S)\), including information from noisy responses, and depends on fixed weights and the fixed-offset parameterization. Estimating \(\pi\) again after a purchase is compatible with a sequence of local designs. Differentiating a prevalence that varies with \(\theta\) would give a different curvature.

Three checks follow directly from the expression.

- At \(\pi=1/2\), \(w_i=p_i(1-p_i)\), the ordinary Bernoulli Fisher weight. The original RIVA probability-variance target uses \([p_i(1-p_i)]^2\).
- For \(0<\pi<1\), exact endpoint predictions give zero weight and \(0\le w_i\le1/2\) because \(D_i\) is a convex combination of \(p_i\) and \(1-p_i\). The corner \((p_i,\pi)=(0,0)\), and its complementary corner, have path-dependent limits. A fully degenerate fitted domain has an undefined balanced conditional target and requires a documented handling rule.
- For interior probabilities and \(p_i\) held fixed, \(\partial_\pi\log w_i=(2p_i-1)/D_i\). Moving \(\pi\) changes different rows by different amounts. Rare-class prevalence errors can change acquisition rankings even though weights stay bounded. With a prevalence supplied separately from \(\sum_i g_i p_i\), the preceding normalization identity need not hold. Domain-specific renormalization would change a minimax objective and belongs in a prespecified sensitivity check.

For a rank-one information atom \(a\), the fixed objective uses an exact covariance update. If \(C=M^{-1}\), its domain trace reduction is \(a^\top C W_d C a/(1+a^\top C a)\). The same Cholesky factorization and triangular solves apply. The exact update concerns the frozen trace objective. Balanced accuracy depends on threshold crossings and requires separate empirical measurement.

In five constructed four-parameter geometries with logit offsets from −12 to +12, a finite-difference check of directional curvature had maximum absolute error \(1.33\times10^{-8}\). The rank-one trace formula agreed with direct inversion within \(1.73\times10^{-17}\). The analytic checks also recovered normalized target mass, equal class masses and positive semidefinite matrices in those geometries.

## Equation-level literature comparison

| Prior work | Mathematical overlap and difference |
|---|---|
| Saerens, Latinne and Decaestecker (2002), §2.2, and Menon et al. (2021), §3 and Appendix A | Reweighting posterior odds to a uniform prior already gives \(q_i\), and class reweighting already induces \(r_i\). Differentiating the reweighted Bernoulli log loss yields the proposed scalar directly. [Saerens et al.](https://doi.org/10.1162/089976602753284446) · [Menon et al.](https://arxiv.org/html/2007.07314) |
| Fithian and Hastie (2014), local case-control sampling | Their information calculation multiplies Bernoulli logistic curvature by the probability that a feature vector is retained. Their local retention depends on the residual of a pilot model and directly changes the training sample. This is a close precedent for the mathematical operation of multiplying an adjusted logistic curvature by the covariate weight. [Local case-control sampling](https://arxiv.org/abs/1306.3706) |
| Sourati et al. (2017) and Ash et al. (2021), BAIT Eq. 4 and Algorithm 1 | A trace of inverse acquisition information times target Fisher information is established. Replacing the numerator with the balanced target Fisher gives the mean-target specialization. The RIVA variant takes the maximum over separately constructed domains and retains its noise-channel information. [Sourati et al.](https://www.jmlr.org/papers/v18/15-104.html) · [BAIT paper](https://proceedings.neurips.cc/paper_files/paper/2021/file/4afe044911ed2c247005912512ace23b-Paper.pdf) |
| Attia, Alexanderian and Saibaba (2018), §3.2, and Sagawa et al. (2020) | Taking a square root of \(W_d\) exhibits the domain trace as goal-oriented A-optimality. A worst-group objective is established in group DRO, where it acts on training losses. RIVA ranks purchases by a worst-domain local posterior trace. [Goal-oriented design](https://arxiv.org/abs/1802.06517) · [Group DRO](https://arxiv.org/abs/1911.08731) |
| Bengar et al. (WACV 2022), Eq. 8 | CBAL penalizes \(\|\Omega-P^\top z\|_1\), matching expected class counts of the selected batch to desired counts. This uses model probabilities to balance purchases. RIVA reweights the predictive target distribution and has no class-count constraint. [CBAL full paper](https://arxiv.org/html/2110.04543) |
| Zhao et al. (2021), MALLS Algorithms 1 and 2 | MALLS uses a medial class distribution for subsampling and importance weights for the resulting label shift. Its batched rule selects uncertainty-ranked items in predicted-class strata. These are distinct acquisition and fitting interventions. [MALLS paper](https://proceedings.mlr.press/v130/zhao21b/zhao21b.pdf) |
| Huang, Bickford Smith and Rainforth (2026 preprint), §§3.2–3.3 | Their general expected posterior loss uses weighted Bregman divergences, which include label-weighted log loss. RIVA's frozen local Fisher matrix and worst-domain trace have a narrower scope than their predictive utility framework. [Loss-Driven Bayesian Active Learning](https://arxiv.org/abs/2604.11995) |
| Li et al., CSW-AL, online August 2026 | The published abstract combines class-aware sampling and minimax annotation-budget allocation across domains. This directly precedes the broad idea of combining class balancing with multidomain minimax active learning. It describes class-difficulty weights and an adaptively constructed ideal domain. The accessible abstract does not establish equation-level equivalence with the RIVA posterior trace. [CSW-AL](https://pubmed.ncbi.nlm.nih.gov/42607614/) |

Fast Approximate Loss Change is a recent precedent for using a tractable approximation to target acquisition under imbalance. It approximates expected loss change and uses posterior-adjusted labels in its imbalance setting. [Kałuża and Janusz](https://doi.org/10.1016/j.asoc.2026.115251)

## What would isolate the empirical contribution

The original proposed four arms use \(p(1-p)\) in ordinary mean Fisher and \([p(1-p)]^2\) in legacy minimax RIVA. That baseline mismatch confounds aggregation with a change of target curvature. Use \(p(1-p)\) and \(w_i\) as the two target levels, and uniform domain mean and domain maximum as the two aggregation levels. Keep unmodified RIVA as a fifth historical control. Pair the four factorial cells on the same purchased evidence, budgets, predictor, candidate menus and evaluation units. The interaction compares the effect of minimax under the balanced target with the effect of minimax under the ordinary Fisher target. In a one-domain study the mean and maximum are identical, so such a cohort contributes evidence on balancing only.

The defensible claim is that the study tests a prior-balanced Fisher target in cost-aware noisy-label minimax posterior design, and measures its effect separately from worst-domain aggregation. The sharp posterior rank/support theorem remains the principal mathematical contribution. This review addresses public technical overlap. The referenced prototype ZIP was absent from the supplied attachment and checked workspace, leaving source-code attribution and exhaustive text similarity unverified. [Existing mathematical contribution](FINAL_MATHEMATICAL_CONTRIBUTION.md)
