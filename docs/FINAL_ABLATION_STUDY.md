# Final ablation study

| Intervention | Controlled comparison and measured result |
|---|---|
| Target-gradient saturation | In identical MIDOG states, re-estimating gradients changes median realized rank from −0.611 to +0.290. The precision-only intervention gives −0.592. |
| Native channel model | Native MIDOG retains a negative rank correlation of −0.206. Native full refits do not improve regret. |
| Annotation rate availability | Known CAMELYON17 simulation rates improve baseline loss. Local ranking remains close to zero. |
| Outcome misspecification | Replacing the conditional target moment by the current forecast gives a squared movement penalty under Brier while holding each candidate refit fixed. |
| Worst-domain switching | Two of 2,560 realized candidate checks switch the worst domain. |
| Initial supervision | The negative MIDOG rank persists and strengthens at 64 rather than 24 opening votes in the earlier probe. Neither opening makes longer-horizon Brier meet the improvement threshold in the new replay. |
| Lookahead | The two-step rollout increases scoring time and barely changes the allocation preference of the fixed-proxy rule. |
| Prices | Adaptive information retains lower mean Brier than one-step proxy acquisition in both higher-price cohorts. |
| Scoring costs | The correction improves over the same-spend RIVA control in the paid arm. The benefits are smaller against an allocation method with access to its entire training budget. |
| Nonlinear head | Random first-vote selection yields lower mean worst-domain Brier than the one-step Brier arm in both tested datasets. |

The final cycle tests one fixed change in acquisition horizon. Joint interventions on the feature extractor, the class prevalence and target calibration are unresolved. [Diagnostic and controls](INFORMATION_RISK_GAP.md) · [Allocation](ANNOTATION_ALLOCATION_RESULTS.md) · [Model validation](FINAL_TRAINING_REPORT.md)
