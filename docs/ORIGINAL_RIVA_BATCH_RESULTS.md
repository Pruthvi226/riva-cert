# Original RIVA joint-batch results

Joint RIVA, same-objective greedy and sequential RIVA, ordinary mean Fisher, BAIT and the published-method adaptations share the opening evidence and candidate access within each lane. Size-four joint policies commit before seeing any new label. Sequential RIVA observes and refits four times within that same menu. The full 64-vote comparison gives both robust and mean-Fisher objective solvers the same nominal iteration time allowance. [BAIT and comparator details](CANONICAL_BAIT_REPRODUCTION.md)

The separate exact catalog replay enumerates all 35,960 size-four combinations in each width-32 menu. It repeats four rounds at two openings. Eight robust and eight mean-Fisher batches per cohort are certified by enumeration, with the chosen objective independently recomputed by direct inversion. The following values average normalized worst-domain balanced-accuracy area over additional votes 0, 4, 8, 12 and 16. Scope is two matched development trajectories per method.

| Cohort | Exact joint RIVA | Greedy minimax | Exact mean Fisher | BAIT | BADGE |
| --- | ---: | ---: | ---: | ---: | ---: |
| CAMELYON17 archival simulated | .73092 | .73092 | .72787 | .73694 | .73850 |
| CAMELYON17 expanded simulated | .76089 | .76089 | .75806 | .75478 | .75584 |
| MIDOG25 | .50000 | .50000 | .50000 | .49990 | .50000 |
| CIFAR-10N expanded | .97796 | .97796 | .97823 | .97840 | .97838 |
| OfficeHome | .49980 | .49980 | .49980 | .49980 | .49980 |

Across the matched archival CAMELYON17 menus at 64 additional votes, the capped joint solver and greedy minimax tie in area at .69713 even though the joint solver certifies 57 of 80 batches. Normalized area is .69730 for within-menu sequential refitting. The mean-Fisher policy reaches .72140 and BAIT reaches .70991. Joint objective feasibility and exactness are measured properties of the posterior trace problem. They provide no evidence that exact trace optimization improves the predictive endpoint. [Per-seed trajectories, full metrics and numerical gaps](evidence/original_riva_scaling/report.json)

The separate width-32 singleton EER replay gives CIFAR-10N areas of .96904 for RIVA, .96992 for mean-Fisher BAIT-style selection and .96966 for EER. All three scored .50000 on MIDOG25. This lane evaluates explicit response-conditioned refits with a fixed reference risk and its own acquisition cadence. It is outside the joint comparison and uses a singleton BAIT-style control. [Per-seed EER trajectories](evidence/original_riva_scaling/report.json)
