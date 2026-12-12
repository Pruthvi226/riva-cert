# Corrected factorial results

The study crossed ordinary versus prior-balanced Fisher curvature with mean versus worst-domain aggregation. Legacy squared-gradient minimax is a fifth control. Four prespecified paired openings per cohort used 32 candidates per menu and 16 additional first votes. The primary development estimand is the normalized trapezoidal area of worst-domain balanced accuracy on additional-cost checkpoints 0, 4, 8, 12 and 16. The same endpoint form and 0.01 meaningful improvement threshold govern the locked confirmatory protocol. [Frozen design](../configs/balanced_factorial.json) · [Confirmatory specification](FINAL_CONFIRMATORY_PACKAGE.md)

| Cohort | A ordinary mean | B ordinary minimax | C balanced mean | D balanced minimax | E legacy minimax |
|---|---:|---:|---:|---:|---:|
| CAMELYON17 | .53581 | .55170 | .53125 | .53789 | .55064 |
| MIDOG 2025 | .44288 | .45576 | .44916 | .44678 | .45801 |
| CIFAR-10N | .96864 | .96864 | .96875 | .96875 | .96862 |
| OfficeHome | .57266 | .54961 | .57217 | .54793 | .53689 |

| Cohort | Balance at mean C−A | Balance at minimax D−B | Minimax at ordinary B−A | Minimax at balanced D−C | Interaction D−C−B+A | D−E |
|---|---:|---:|---:|---:|---:|---:|
| CAMELYON17 | −.00457 | −.01381 | +.01589 | +.00665 | −.00925 | −.01275 |
| MIDOG 2025 | +.00628 | −.00898 | +.01288 | −.00238 | −.01526 | −.01123 |
| CIFAR-10N | +.00011 | +.00011 | .00000 | .00000 | .00000 | +.00012 |
| OfficeHome | −.00049 | −.00168 | −.02304 | −.02424 | −.00119 | +.01104 |

The observed interaction was negative on the three multidomain cohorts. Ordinary minimax had a positive descriptive effect on CAMELYON17 and MIDOG, and a negative effect on OfficeHome. In MIDOG, balancing improved the mean-target area by .00628 and reduced the minimax area by .00898. The single-domain CIFAR-10N check produced identical paired acquisition paths across the two aggregations. In OfficeHome, Balanced RIVA improved on legacy RIVA by .01104, while ordinary mean Fisher remained ahead by .02472. These effects give no evidence of a consistent balancing and minimax advantage. [All paired metrics, seed effects and conditional intervals](evidence/balanced_factorial/paired_effects.csv) · [Factorial effect figure](evidence/balanced_factorial/factorial_effects.pdf)
