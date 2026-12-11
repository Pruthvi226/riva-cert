# Information score versus post-refit Brier improvement

The final release follows this fixed-state diagnostic with a 36-unit matched comparison of one-step and two-step Brier acquisition. The unpriced proxy mostly spent the budget on repeats in the noisy cohorts. Two-step improvement over one step fell below 0.005 in every cohort and opening. The paid residual condition had a stronger effect in the small CAMELYON17 simulator, where independent clinical validation remains unavailable. [Final allocation](ANNOTATION_ALLOCATION_RESULTS.md) · [Paired statistical results](FINAL_STATISTICAL_ANALYSIS.md)

The diagnostic froze a label-blind inventory of 32 new first responses per fitted state. It computed all competing scores, fitted both possible responses for each action, and then obtained the recorded response through a separate diagnostic oracle. The realized gain uses that response and evaluates the resulting fitted model on the outcome cohort. Simulated expected gain weights the two fitted branches by the model's response probabilities. The two quantities answer different questions. For CAMELYON17 those first responses are themselves simulated at declared error rates. OfficeHome uses a clean binary label and MIDOG and CIFAR-10N use recorded human votes. [Protocol](../configs/information_risk_protocol.json) · [Record-level diagnostic](evidence/information_risk_diagnostic.json)

The 80 fitted states crossed two role assignments, two initial sizes and four seeds. The CAMELYON17 known-response control uses the same states and candidate responses as its learned-channel comparator. There are 2,560 model–action checks, including 512 paired controls on shared candidates. Each rank correlation is computed within a 32-item pool and the table reports the median across its 16 fitted states. Reported losses use weighting per patient, specimen or image within each domain. The fixed-state plot shows the first registered 64-vote MIDOG state. [Predicted versus realized values](evidence/information_risk_fixed_state.svg) · [Grouped results and sensitivity](evidence/information_risk_alignment.svg)

| Development cohort | Local information Spearman | Local information Kendall | Top-five agreement | Full-refit trace Spearman | Paid residual Spearman | Harmful realized refits |
|---|---:|---:|---:|---:|---:|---:|
| OfficeHome | +0.708 | +0.520 | 0.400 | +0.437 | −0.345 | 0/512 |
| CAMELYON17-WILDS, fitted channel | −0.064 | −0.105 | 0.538 | −0.013 | −0.019 | 386/512 |
| CAMELYON17-WILDS, simulator rates given | −0.060 | −0.107 | 0.512 | −0.032 | −0.075 | 379/512 |
| CIFAR-10N | +0.380 | +0.264 | 0.375 | +0.391 | −0.092 | 178/512 |
| MIDOG 2025 | −0.611 | −0.458 | 0.075 | +0.276 | −0.103 | 450/512 |

The MIDOG availability scope is conditional on provided mitotic locations and uses panel-majority classification as the evaluation reference. The negative correlation became stronger from 24 to 64 initial votes (median −0.336 to −0.707), which limits a pure insufficient-label explanation. The lower-dimensional local posterior approximation is a plausible explanation because actually refitting the response and recomputing the trace reverses the ranking trend. That recomputation also changes the prediction gradients. A paired mechanism control therefore re-estimates the precision and the target gradients separately on the same MIDOG states. It was designed after the diagnostic and evaluated before the adaptive comparison. [Mechanism artifact](evidence/information_risk_controls.json)

| MIDOG constraint after a hypothetical refit | Median realized Spearman | Mean realized regret |
|---|---:|---:|
| Freeze gradients and use the nominal rank-one information update | −0.611 | 0.004264 |
| Re-estimate precision and freeze the target gradients | −0.592 | 0.004257 |
| Keep the nominal information update and re-estimate target gradients | +0.290 | 0.003135 |
| Re-estimate both precision and target gradients | +0.276 | 0.003344 |

With the refit and evaluation held fixed, changing the target gradients accounts for the ranking reversal in this control. Changing only information precision does little. This identifies the operative term in the calculated surrogate, not a population cause. The gradient change depends on the refitted probability and can reward confidence even when the forecast moves away from the true conditional mean. [Target-gradient example](SURROGATE_ALIGNMENT_THEOREMS.md)

Changing only the timing of the worst-domain maximum is not a sufficient explanation here. The realized worst domain changed in 2 of 2,560 checks, both under the CAMELYON17 known-response control. The paired known-channel intervention lowered mean baseline worst Brier in CAMELYON17 from 0.37628 to 0.32745 but the local information ranking stayed close to zero. Fitted-channel CAMELYON17 had mean grouped calibration error 0.28944 and very few evaluation patients. MIDOG had mean calibration error 0.07557. Different calibration scales, cohorts and targets limit direct comparison of these magnitudes.

The evaluation-side alignment intervention holds every candidate refit fixed and replaces the conditional label moment by a convex combination of the current forecast and the recorded reference. At the current-forecast endpoint all nonzero movements are detrimental under Brier, as predicted by proper scoring. At the actual-reference endpoint observed outcomes produce the harms above. This isolates the mathematical residual term in the exact loss expansion. It does not diagnose the biological or annotation origin of all population misspecification. [Brier derivation](SURROGATE_ALIGNMENT_THEOREMS.md)

The fitted outcomes refer to strictly separate development roles. CAMELYON17, CIFAR-10N and MIDOG use the restored cache with exact joins to official training annotations; OfficeHome divides its verified development scoring features and labels into disjoint halves within domain. Swapping scoring and outcome roles produces two development assignments. It does not produce independent datasets. [Data and predictive protocol](FINAL_PREDICTIVE_EXPERIMENTS.md)

## Sensitivity to the original joint channel head

The original RIVA head jointly fits two channel parameters with the classifier and includes their nuisance coordinates in the information matrix. The native sensitivity analysis uses the same opening training items and 32 candidate draws, and purchases only the first vote and four panel references in the opening. It therefore gives an adjusted likelihood and avoids relying on the repeat-label plug-in head. All 48 states completed. [Native evidence](evidence/information_risk_native.json)

| Native development cohort | Local information Spearman | Refit information Spearman | Local regret | Refit regret |
|---|---:|---:|---:|---:|
| CAMELYON17-WILDS | +0.001 | −0.024 | 0.015756 | 0.022834 |
| CIFAR-10N | +0.299 | +0.329 | 0.003618 | 0.003427 |
| MIDOG 2025 | −0.206 | −0.111 | 0.005676 | 0.005729 |

The MIDOG sign remains negative in the original head. The strong positive reversal after recomputing the trace is specific to the matched plug-in experiment. On the native head it improves the MIDOG rank correlation modestly and does not improve its realized regret. The principal failure survives the change of model, while the proposed optimization response does not.
