# Annotation-value evidence audit

This audit recomputed paired endpoint differences from published compressed replay ledgers at the same role and seed, with 64 opening first votes, four paid repeat-and-reference tuples and the 36-unit additional checkpoint. The 260 earlier adaptive trajectories and 368 final-release trajectories sum to the 628 cited in the brief. The priority review uses the recorded experiments. [Earlier trajectories](evidence/information_risk_adaptive.json) · [Final release manifest](FINAL_RELEASE_MANIFEST.json) · [Paired ledger recomputation](evidence/annotation_value_recheck.json)

## Recorded change in purchases

| Cohort and policy | First-vote units | Repeat units | Training-reference units | Scoring-reference units | Mean worst Brier |
|---|---:|---:|---:|---:|---:|
| CAMELYON17 adaptive information | 7.50 | 3.50 | 25.00 | 0.00 | 0.34710 |
| CAMELYON17 unpriced two-step Brier | 1.75 | 34.25 | 0.00 | 0.00 | 0.47385 |
| CAMELYON17 paid two-step Brier | 0.00 | 0.00 | 30.00 | 6.00 | 0.34128 |
| CAMELYON17 RIVA with scoring spend | 30.00 | 0.00 | 0.00 | 6.00 | 0.45845 |
| MIDOG adaptive information | 25.50 | 2.50 | 8.00 | 0.00 | 0.21117 |
| MIDOG unpriced two-step Brier | 0.25 | 35.75 | 0.00 | 0.00 | 0.21599 |
| MIDOG paid two-step Brier | 1.00 | 0.50 | 20.50 | 14.00 | 0.20763 |
| MIDOG RIVA with scoring spend | 22.00 | 0.00 | 0.00 | 14.00 | 0.21975 |
| MIDOG adapted ActiveLab | 35.50 | 0.50 | 0.00 | 0.00 | 0.20863 |

Paid two-step Brier beat its unpriced version in all four pairs in each cohort and adaptive information in three of four pairs in each. The paid-minus-adaptive-information means were −0.005817 in CAMELYON17 and −0.003539 in MIDOG. Against adapted ActiveLab, the MIDOG difference was −0.000998, with two of four pairs better. CAMELYON17 uses simulated responses with two outcome patients per hospital in each role assignment. The MIDOG panel majority can depend on an acquired vote. [Aggregate results](evidence/final_release/final_development_metrics.csv) · [Data provenance](FINAL_DATASET_UTILIZATION.md)

The paid and same-spend RIVA arms share the scoring expenditure. The RIVA control sees only first votes, and paid Brier also sees repeats and training-pool references. The unpriced-to-paid comparison changes money available for model updates. Neither comparison isolates the information value of scoring labels. At 36 additional units the ordinary policy spends 95.1% of CAMELYON17 and 99.3% of MIDOG units on repeats. The paid rule shifts to training references. The fixed-proxy identity explains why small prediction changes can score well, but the archived adaptive ledgers lack per-candidate counterfactual utilities for all four action types. The effects of the channel probabilities, shortlist design and continuation remain separate hypotheses. [Proxy identity](UTILITY_ESTIMATION_THEOREM.md) · [Matched contrast](ADAPTIVE_REFERENCE_ACQUISITION.md)
