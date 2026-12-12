# Predictive superiority verdict

Neither prospective diagnostic met its continuation rule. The research stopped at the configured 48-state limit. The study used 124.13 CPU seconds of its 600-second ceiling. It stopped because the fixed-state allocation was exhausted and the evidence did not justify moving to adaptive experiments on the same evaluation units.

| New opening cohort | Newton hard worst regret | Best matched control, iteration 1 | Newton smoothed worst regret | Best matched control, iteration 2 |
|---|---:|---:|---:|---:|
| CAMELYON17 | .01546 | Fixed-reference RIVA, .00952 | .04168 | Weighted EPIG, .01180 |
| MIDOG 2025 | .00019 | EPIG, .00000 | .05855 | EPIG, .01045 |
| CIFAR-10N | .00678 | MEZL, .00026 | .00785 | Fixed-reference RIVA, .00083 |
| OfficeHome | .00000 | All tied at .00000 | .00000 | All tied at .00000 |

These are opening-level observed realized regret results. The strongest controls were allowed to vary by cohort, and the gate compared each primary variant with all measured controls on the same openings. The tests use the required .05 paired Spearman and .005 regret gains and require at least two qualifying cohorts including MIDOG. Neither successor qualified in any cohort.

The existing confirmatory target remains an absolute .01 improvement in normalized worst-domain balanced-accuracy learning-curve area. No adaptive curves were produced for these successors, and no superiority or annotation-efficiency decision can be made at that endpoint. Independent evaluation and the superiority-conditioned manuscript, supplementary PDF and presentation release remain pending. The negative results support a study of the limitations of using model refit predictions to choose annotations. [Gate record](evidence/refit_approximation/verdict.json) · [Publication verdict](FINAL_PUBLICATION_VERDICT.md)
