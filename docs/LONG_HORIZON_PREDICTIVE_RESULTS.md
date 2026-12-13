# Matched 64-vote development trajectories

The primary pilot integrates worst-domain balanced accuracy at 0, 16, 32, 48 and 64 additional paid first votes, dividing the trapezoidal area by 64. The five-seed fixed-menu comparisons include all compatible batch controls. Total spending also includes opening votes, calibration tuples when applicable, and the paid scoring references. The 16-vote prefix integrates 0, 4, 8, 12 and 16 separately. [Numerical learning curves](evidence/original_riva_scaling/curves.csv) · [Learning curves figure](evidence/original_riva_scaling/learning_curves.pdf)

| Fixed-menu cohort | End cost | RIVA | BAIT | Highest-area other control |
| --- | ---: | ---: | ---: | --- |
| CAMELYON17 archival, simulated | 600 | .69713 | .70991 | Mean Fisher .72140 |
| CAMELYON17 archival, clean votes | 588 | .82735 | .82643 | Mean Fisher .83173 |
| CAMELYON17 expanded, simulated | 600 | .75918 | .74310 | Batch EPIG .75800 |
| MIDOG25 | 730 | .49984 | .49998 | Several tied at .50000 |
| CIFAR-10N expanded | 652 | .97144 | .97145 | BEMPS .97225 |
| OfficeHome, PCA128 | 672 | .59289 | .59515 | Mean Fisher .59785 |

The full-inventory run compares RIVA, BAIT, BADGE, entropy and random on two fixed openings per cohort. This limited comparison uses matched spending and model fitting. In CIFAR-10N, RIVA area is .97812, BAIT .97857 and entropy .97943. In OfficeHome, RIVA area is .50000, BAIT .62750 and entropy .64665. In MIDOG, RIVA ties a control at .50000 and BAIT records .49990. In archival CAMELYON17, full-pool RIVA and BAIT record .80085 and .80524 under the simulated channel and .83352 and .83509 with clean votes. A width comparison must pair the same openings, since the full-pool run reuses only two of the five fixed-menu seeds.

On expanded CAMELYON17's fixed menus, RIVA leads BAIT by .01608 and batch EPIG by .00118. Three of the five paired differences against batch EPIG are positive. In the exploratory full-pool lane, RIVA reaches .75877, BAIT .71729 and BADGE .74723. The two differences against BADGE are +.00160 and +.02148. Full-pool batch EPIG was not run. Neither lane supports a reliable grouped interval at two patients per hospital, and the positive signal uses simulated responses. RIVA and BAIT reach the historical joint .55 worst-domain balanced accuracy and .30 minority-recall target at the same opening cost in all five expanded CAMELYON17 fixed histories. The same holds on expanded CIFAR-10N, while neither policy reaches both targets in any MIDOG replay. The release includes first observed target costs for all policies and seeds.

| Expanded CAMELYON17 fixed menus | End worst-domain BA | Minority recall | Specificity | Macro-F1 | Worst Brier | AUROC | AUPRC | Mean wall time, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint RIVA | .7745 | .8469 | .8459 | .8392 | .1438 | .9445 | .9397 | 7.30 |
| BAIT | .7613 | .8363 | .8253 | .8278 | .1483 | .9389 | .9303 | 1.16 |
| Batch EPIG | .7757 | .8580 | .8456 | .8430 | .1436 | .9465 | .9420 | 1.10 |

The feasibility pilot stops at 64 additional votes. A .01 advantage over BAIT and the strongest compatible control was not established. The limited pathology outcome groups, rare-class support and full-pool optimization gaps weaken the case for extending to 128, 256 or 512 updates in this cycle. No learning trajectory beyond 64 votes is estimated. Additional supervised opening votes were tested separately at up to 1,024. [Common model and opening diagnostics](COMMON_MODEL_HEADROOM.md) · [Paired statistics](FINAL_STATISTICAL_ANALYSIS.md)
