# Rank/support validation on expanded fitted geometries

The audit whitens fitted targets by the existing posterior precision, compresses exact coordinate contrast support, and runs sequential domain elimination. It compares rank-one and rank-two convex cap bounds with the existing verified rank-specific certificate whenever the fitted envelope admits that check. The full feasible 48-action singleton and pair catalogs independently verify the objective. A separate 32-action rank-four enumeration compares every objective minimum and tie set after the original spectral and verified inventory screens.

Wider inventories also run the existing bounded Frank–Wolfe solver and independently recompute its selected maximum trace with a direct inverse. A verified feasible objective and lower bound still leave a gap when the wall limit expires. The rank/support theorem and arbitrary positive definite cap proof stay as in the tagged release. The finite inventory is a subset of the theorem's feasible family. A failed certificate can coexist with finite-inventory redundancy. [Theorem and proof](FINAL_MATHEMATICAL_CONTRIBUTION.md) · [Measured cases](evidence/original_riva_scaling/report.json) · [Optimization table](evidence/original_riva_scaling/optimizer.csv)

| Fitted opening | Domains removed at rank 1 / 2 / 4 | Rank-specific additions at rank 1 / 2 | Rank-four full / screened including screening, seconds |
| --- | --- | --- | --- |
| CAMELYON17 archival | 2 / 2 / 2 of 3 | 0 / 0 | .304 / .252 |
| CAMELYON17 expanded | 2 / 2 / 2 of 3 | 0 / 0 | .279 / .213 |
| MIDOG25 | 6 / 6 / 6 of 7 | 0 / 0 | .264 / .230 |
| OfficeHome | 2 / 2 / 2 of 3 | 0 / 0 | .204 / .240 |

Rank-one and rank-two coordinate support stayed at all 129 fitted coordinates. At rank one, certificate search alone cost more than complete 48-batch scoring in every case. At rank two, CAMELYON17 and OfficeHome recover the certificate cost in these single evaluations, while MIDOG does not. Rank four preserves the exact objective and tie set for all four fitted catalogs. CIFAR-10N has one domain, so there is no redundancy test. The measured reduction comes from the existing bounds. The audit finds no additional rank-specific deletion in the measured geometries.
