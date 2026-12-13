# Estimating the original scoring matrices

Normalize each group by its patch count and each hospital by its scoring-patient count. For the unchanged squared probability-gradient matrix, compare each nested cap to all 18,177 scoring patches across the six scoring patients. This estimates conditional error relative to the admitted finite scoring set. It is not an estimate of error against a population of new hospitals or patients. No outcome labels enter the matrices.

| Cap per patient | Used rows | Mean relative Frobenius error across hospitals, range across openings | Mean relative operator error | Candidate rank correlation | Shared greedy batch items |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 96 | .200–.250 | .174–.225 | .970–.993 | 4/4 |
| 64 | 384 | .094–.095 | .070–.083 | .990–.997 | 4/4 |
| 128 | 768 | .061–.064 | .047–.049 | .993–.998 | 4/4 |
| 256 | 1,297 | .047–.057 | .035–.047 | .997–.999 | 4/4 |
| 512 | 2,247 | .017–.019 | .012–.014 | .998–1.000 | 4/4 |
| All | 18,177 | 0 | 0 | 1.000 | 4/4 |

Relative operator error and largest eigenvalue-vector drift use the full target's largest eigenvalue as denominator. The archive records the eigenvalue drift per hospital alongside the opening risk order, exact coordinate support, ranks and full-target scores of the selected batches. The order of the three trace risks is stable at every patch cap. Exact contrast support remains dense. Dropping one scoring patient instead changes risk order in six of twelve comparisons. Some leave-one-patient subsets still contain over 14,000 patches, with candidate correlation as low as .667 and batch overlap as low as one item. Patch density and patient composition affect these targets differently.

| Cap per patient | Joint RIVA area | Mean with identical RIVA targets | Batch EPIG |
| ---: | ---: | ---: | ---: |
| 16 | .74983 | .75899 | .75343 |
| 64 | .74598 | .75608 | .76403 |
| 128 | .75980 | .75668 | .76237 |
| 256 | .75040 | .75604 | .75764 |
| 512 | .75163 | .75563 | .75724 |
| All | .74943 | .75394 | .75662 |

The complete adaptive curves above use the first two preselected seeds on the expanded pool. They describe sensitivity and do not select the best cap. More precise matrix estimates did not yield a monotone improvement in the predictive endpoint. The small patch caps already preserve the initial chosen batch. Differences can emerge after refitting on the later paths. [Target diagnostics](evidence/information_quality/report.json) · [Adaptive cap results](evidence/information_quality/target_caps.csv)
