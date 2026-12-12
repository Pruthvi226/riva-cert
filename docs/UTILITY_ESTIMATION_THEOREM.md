# Paired Brier utility under adaptive reference sampling

## Estimand and conditional unbiasedness

Fix a finite scoring population with row weights \(w_{di}\) in each domain \(d\), normalized to sum to one. RIVA assigns equal total weight to each patient or specimen within its domain, then equal weight to rows within each unit. At round \(t\), condition on the full pre-draw history. Freeze the candidate predictors \(p_0,p_a\), the proxy \(q_i\), and the probabilities \(\pi_i\) used to sample a scoring row. Define \(g_{ai}(y)=(p_{0i}-y)^2-(p_{ai}-y)^2\). This function is affine in \(y\), with the exact residual

\[
g_{ai}(Y_i)-g_{ai}(q_i)=2(p_{ai}-p_{0i})(Y_i-q_i).
\]

Write \(S\) for the observed rows and \(U\) for their complement. Given one draw \(I\) from \(U\), an estimator of the *current* candidate's finite-domain utility is

\[
\widehat G_{da}
=\sum_{i\in S}w_{di}g_{ai}(Y_i)
+\sum_{i\in U}w_{di}g_{ai}(q_i)
+\frac{w_{dI}}{\pi_I}\,[g_{aI}(Y_I)-g_{aI}(q_I)] .
\]

Assume scoring labels represent the target outcome and \(\pi_i>0\) for every unobserved term with a potentially nonzero residual. Taking expectation under the draw probabilities cancels the denominators, giving \(\sum_i w_{di}g_{ai}(Y_i)\), conditional on the history and fixed population. An observed row can be included by its exact current loss, even when the current predictors depend on earlier labels. The fresh draw must come after the predictors and proposal are fixed. One shared draw gives a vector estimate across fixed candidates. The same argument applies to each fixed candidate-response branch and to losses themselves. If rows are sampled in clusters, the correction operates on the total contribution of the sampled cluster, with its sampling probability. If a patient is drawn first and a single row is drawn within it, the row probability is the product of those two probabilities.

This is a residualized importance-sampling identity applied to weighted paired Brier loss. It has precedents in prediction-powered inference, active model comparison and adaptive finite-population inference. The new project-specific object is the array of losses from hypothetical annotation refits, not the underlying estimator. [Paired active comparison](https://proceedings.neurips.cc/paper/2012/hash/92fb0c6d1758261f10d052e6e2c1123c-Abstract.html) · [Active model selection, Eq. 6](https://doi.org/10.1007/s10994-024-06603-1) · [Prediction-powered active testing, §3](https://arxiv.org/html/2607.08347v2#S3) · [Pro-Active Inference, §2](https://arxiv.org/html/2610.34681v1)

## Guarantees after adaptation

- Repeated fresh draws for a **frozen target** can support simultaneous time-uniform bounds under a suitable sampling design and predictable bounded increments. Fixed-time intervals require separate control when repeated or used to stop.
- Predictors, candidate pools and branch probabilities can change between rounds. Unbiased increments then estimate a sequence of changing targets. Their average generally does not estimate the last predictor's utility. The old residual evaluated against a predictor selected using that same label is not a fresh draw. For a counterexample with a mean-label estimand, take two equally weighted rows with labels 0 and 1 and draw one uniformly. Fit a proxy that predicts the observed value on the sampled row and 1 on the other row. Reusing the same draw to correct that proxy gives zero residual, so the imputed estimate is \(1/2\) or \(1\) with equal probability. Its expectation is \(3/4\) even though the finite-population mean is \(1/2\).
- A fixed jointly covered candidate set supports a post-selection utility bound for whichever member is selected. It does not make the maximum estimated utility unbiased. Independent outcome data remain necessary for the project's final assessment. [Confidence sequences without replacement](https://proceedings.neurips.cc/paper/2020/hash/e96c7de8f6390b1e6c71556e4e0a4959-Abstract.html) · [Adaptive holdout reuse](https://arxiv.org/abs/1506.02629)

## Worst-domain and response-probability error

If two domain risks are both \(1/2\), and their unbiased estimates are \(1/2+Z\) and \(1/2-Z\) for nonzero symmetric \(Z\), the estimated maximum has expectation \(1/2+\mathbb E|Z|\). A difference of two such maxima can be biased in either direction. Domain-wise unbiasedness therefore yields neither unbiased worst-domain utility nor an unbiased ranking after selection.

Let \(\ell_{adz}\) be the domain risk after action \(a\) and response \(z\), and \(m_{az}=\max_d\ell_{adz}\). For fixed branch predictions, suppose all risks used to form \(\widehat m\) are simultaneously within \(\varepsilon\) of their targets. If the response law has total-variation error at most \(\tau_a\), then

\[
\left|\sum_z\widehat Q_a(z)\widehat m_{az}-\sum_z Q_a(z)m_{az}\right|
\leq \varepsilon+\tau_a\,[\max_z m_{az}-\min_z m_{az}] .
\]

The maximum is 1-Lipschitz in the maximum norm. The total-variation term follows by subtracting the minimum branch risk, bounding the centered score by its range and applying the defining total-variation bound. For binary responses, the term is exactly \(|\widehat Q_a(1)-Q_a(1)|\,|m_{a1}-m_{a0}|\) when only the response probabilities are changed. A fitted probability error tolerance requires a separate justification. If a channel-model change also changes the fitted branch forecasts, those errors must be covered separately. Equal-budget comparisons should use terminal loss or feasible continuation. Per-unit utility bounds for a greedy rule can be divided by positive prices and interpreted for that per-unit objective only.

## Fixed-proxy diagnostic identity

With \(q=p_0\), the imputed domain gain for a hypothetical predictor is \(-\sum_i w_{di}(p_{ai}-p_{0i})^2\). Every domain therefore gives a nonpositive gain and the maximum domain loss cannot decrease under the imputed label distribution. This holds for any fixed branch and explains a built-in preference for little or no forecast movement with all else fixed. It does not identify why the released policy prefers repeats on a given dataset. Shortlist restrictions, fitted response probabilities, and boundary conditions may also change that preference. The existing code applies the same frozen proxy while comparing hypothetical branches. [Earlier Brier derivation](SURROGATE_ALIGNMENT_THEOREMS.md) · [Released implementation](../scripts/benchmark_final_development.py)
