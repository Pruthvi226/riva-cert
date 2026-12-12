# Direct Bayesian decision acquisition

Let \(p_{is}\) be the clean class probability of a fresh candidate under posterior draw \(s\), and \(P_{js}\) the prediction for target row \(j\). With a fixed first-vote false-positive rate \(a\) and sensitivity \(b\), the response probability per draw is \(Q_{is}=a(1-p_{is})+bp_{is}\). Write \(L_{is1}=Q_{is}\) and \(L_{is0}=1-Q_{is}\). Conditional on separate items and independent responses and labels given the model, the finite posterior calculation is

\[
z_{ir}=S^{-1}\sum_s L_{isr},\qquad
\hat p_{ijr}=\frac{\sum_s L_{isr}P_{js}}{\sum_s L_{isr}}.
\]

The weights of a nonempty branch sum to one. A zero-mass branch contributes zero and uses an arbitrary finite fallback prediction. The code uses the current predictive mean for that fallback. Multiplying by \(z_{ir}\) and summing over responses recovers \(S^{-1}\sum_s P_{js}\) exactly in the finite posterior. A constant response likelihood across draws leaves the predictive distribution unchanged. With \((a,b)=(0,1)\), this is the clean-label pairwise marginal calculation in Mussmann et al., §7.2, equations 17–19. Importance reweighting and shared matrix multiplication implement the same identity. [Bayesian EER](https://arxiv.org/html/2211.09283#S7.SS2) · [Code](../src/riva_cert/risk/decision_acquisition.py)

For normalized group weights \(g_{jd}\), a fixed probability cutoff \(t\), and \(h_j=1[\hat p_j\ge t]\), the domain loss is

\[
r_d(\hat p,h)=\tfrac12\left(
 \frac{\sum_j g_{jd}\hat p_j(1-h_j)}{\sum_j g_{jd}\hat p_j}
+\frac{\sum_j g_{jd}(1-\hat p_j)h_j}{\sum_j g_{jd}(1-\hat p_j)}
\right).
\]

If a predicted class has exactly zero mass, the diagnostic averages over supported predicted classes. This ratio is the balanced risk of a randomly drawn weighted target row under the posterior predictive joint distribution. In a finite labeled evaluation cohort, the class denominator is itself random. The expectation of the finite empirical ratio generally differs from its ratio of expectations. The posterior target predictions alone also do not recover that expectation when outcomes are dependent. The diagnostic therefore evaluates realized balanced accuracy after actual response-conditioned refits separately.

The score is \([\rho(r_\mathrm{now})-\sum_r z_{ir}\rho(r_{ir})]/c_i\), with \(\rho\) the domain mean or maximum. The per-response maximum allows the worst domain to switch and dominates the maximum of expected domain losses by convexity. The ordering is already explicit in RIVA's original research protocol. A fixed deployed cutoff and a nonlinear ratio permit negative estimated gains. For example, take two equally weighted target rows in one domain and equiprobable particles with predictions \((.85,.49)\) and \((.99,.16)\). Let the response reveal the particle. At cutoff .5, both branch classifiers predict positive for the first row only. The current ratio loss is .183502 and the branch losses average .185960. The balanced score is negative even though the classifier's decisions stay fixed. Ordinary 0–1 EER gives zero here by the law of total expectation. This difference follows from branch-specific class normalization. [Original switching example](RESEARCH_PROTOCOL.md) · [Numerical regression tests](../tests/test_decision_acquisition.py)
