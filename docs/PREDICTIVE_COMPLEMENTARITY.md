# Predictive complementarity on matched annotation menus

For a set of votes $S$, let $G(S)$ be the expected improvement in the grouped outcome metric from exact response-conditioned refits. Pair interaction is $G(\{a,b\})-G(\{a\})-G(\{b\})$. The response mass for $(r,s)$ averages $p(R_a=r\mid\theta)p(R_b=s\mid\theta)$ over 256 shared draws from the opening Gaussian posterior. Conditional independence given the common parameters defines the working channel. Integrating the draws preserves parameter-induced response dependence. Actual MIDOG annotator dependencies can extend beyond this model. Joint and marginal probability checks passed to $10^{-12}$. The largest entrywise difference from a 1,024-draw integral was .02875. The largest observed difference from multiplying marginal positive-response probabilities was .01375. [Frozen protocol](../configs/pair_complementarity.json) · [Measured evidence](evidence/pair_complementarity/report.json)

The benchmark enumerated 120 unordered pairs and four response branches per completed opening. Different methods shared the same opening fit, paid scoring evidence, candidate menu, fixed threshold, grouped outcomes and two-vote costs. CAMELYON17 uses simulated votes and exhausted its CPU allowance during the second complete menu. MIDOG uses recorded expert votes, CIFAR-10N uses recorded crowd responses and OfficeHome uses the clean benchmark channel. Across 11 openings, the run evaluated 1,320 pairs and 5,280 hypothetical pair refits. Outcomes were read for diagnostic evaluation after all selections and response-dependent branch choices were fixed.

| Cohort | Menus | Pairs with interaction ≥ .005 | Mean best expected gain | Mean diagnostic oracle gap over top-two singleton | Newton mean interaction | Newton expected gap over top-two singleton |
|---|---:|---:|---:|---:|---:|---:|
| CAMELYON17 | 2/3 | 8/240 | −.00062 | .01245 | −.00238 | .00000 |
| MIDOG25 | 3/3 | 37/360 | .00397 | .00569 | −.00384 | −.00564 |
| CIFAR-10N | 3/3 | 0/360 | .00131 | .00257 | .00058 | .00041 |
| OfficeHome | 3/3 | 0/360 | .02108 | .01050 | −.00183 | .00263 |

The OfficeHome oracle gap coexists with weak pair interaction. A pair can outperform the scoring-rule choices because the outcome oracle sees withheld labels, even when the pair's gain is nearly additive. In MIDOG the score missed useful interactions. Exact scoring reproduced the same pattern and therefore provides direct evidence against refit error as its sole cause.

| Cohort | Newton realized worst BA | Minority recall | Specificity | Macro-F1 | Worst Brier change |
|---|---:|---:|---:|---:|---:|
| CAMELYON17 | .02774 | −.00522 | .02962 | .01102 | .00579 |
| MIDOG25 | −.01053 | −.00537 | .00601 | .00477 | .00099 |
| CIFAR-10N | .00356 | .01688 | .01688 | .00091 | −.00032 |
| OfficeHome | .00499 | .00000 | .00857 | .00405 | −.00026 |

Each cell is a mean change from the common opening. Lower Brier is better. Recall and specificity are the archived endpoint reductions and can summarize different domains from worst BA. These short fixed-state effects complement the earlier failed adaptive two-step Brier study, whose strongest gain over one-step remained below .005. [Per-opening paired results](evidence/pair_complementarity/paired_results.csv) · [Earlier two-step evidence](../paper/overleaf/results.tex)
