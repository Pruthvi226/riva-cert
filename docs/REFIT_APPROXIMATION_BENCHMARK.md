# Response-conditioned refit approximation

For a paid row with logit $z$, let $p=\sigma(z)$ and $q=P(Y=1\mid z,\text{evidence})$ under the fitted binary channel. The marginal negative log-likelihood has logit gradient $g=p-q$ and curvature $h=p(1-p)-q(1-q)$. The opening Hessian is $H=\lambda I+X^\top\operatorname{diag}(h)X$. Fresh-vote responses leave the fitted plug-in channel unchanged because no new paid reference accompanies them. The branch gradient contribution is $g_r x$ and the Hessian correction is $h_rxx^\top$.

For an opening at stationarity, the influence change is $-g_rH^{-1}x$. The single Newton change is that vector divided by $1+h_rx^\top H^{-1}x$. QR restricts the low-rank data curvature to the paid feature span, and the orthogonal complement is inverted with the ridge term. The implementation records eigenvalue floors, non-positive updated curvatures and stationarity residuals. No floor or fallback was triggered in the 48 measured states. Numerical tests verify the derivatives and full-space solve for clean and noisy channels. These are applications of standard influence and Newton updates. [Koh and Liang](https://proceedings.mlr.press/v70/koh17a.html) · [Infinitesimal jackknife](https://arxiv.org/abs/1806.00550) · [Implementation](../src/riva_cert/risk/refit_approximation.py)

| New openings, iteration 1 | Influence probability MAE | Newton probability MAE | Newton threshold disagreements | Newton exact-score top match | Newton score path | Full branch fits |
|---|---:|---:|---:|---:|---:|---:|
| CAMELYON17 | .000393 | .000437 | .0936% | 2/4 | 75.42 ms | 253.70 ms |
| MIDOG 2025 | .000983 | .000965 | .0169% | 2/4 | 21.71 ms | 130.42 ms |
| CIFAR-10N | .001217 | .000518 | .0417% | 4/4 | 15.93 ms | 131.53 ms |
| OfficeHome | .001225 | .000667 | .0000% | 4/4 | 8.90 ms | 91.35 ms |

Probability MAE averages over responses, candidates and grouped scoring contexts. Top-match compares the first selected item under the same worst-domain fixed-reference loss using the exact branch predictions. The OfficeHome matches include flat scores, and its observed BA signal was constant. Median wall time for the Newton score path includes shared calibration-independent scoring work, local directions and threshold-risk scoring. Full branch fits cover 32 conditional fits and exclude evaluation. Shared openings appear in the separate clock ledger. Processes overlapped on the same CPU, so wall results apply to the measured diagnostic and do not establish transfer to active trajectories. [Approximation table](evidence/refit_approximation/approximation.csv) · [Resource ledger](evidence/refit_approximation/resources.csv) · [Figure](evidence/refit_approximation/refit_and_decision.pdf)
