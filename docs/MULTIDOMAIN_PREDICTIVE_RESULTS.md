# Multi-domain predictive results

The new DomainNet development task has six natural domains and 4,032 deduplicated outcome groups. It compares vehicles and mammals on a fixed ResNet-50 PCA128 model, with a shared opening and independent scoring and outcome roles inside the publisher's training split. Every primary method gets 96 matched candidates each round, a size-four batch and the same purchased labels budget. The noiseless reference replay and simulated annotation replay are separate. [Frozen protocol](LARGE_SCALE_RESEARCH_PROTOCOL.md) · [Learning curves](evidence/multidomain/learning_curves.pdf)

| 128-vote development cohort | Histories per method | Joint RIVA area | BAIT area | Highest-area measured control |
| --- | ---: | ---: | ---: | --- |
| DomainNet clean references | 10 | .71045 | .73314 | BAIT .73314 |
| DomainNet simulated votes | 3 | .64841 | .69420 | BAIT .69420 |
| MIDOG25 recorded votes | 3 | .47512 | .48121 | Entropy .48211 |
| CIFAR-10N recorded votes | 3 | .97938 | .98054 | Entropy .98062 |
| OfficeHome clean references | 3 | .55685 | .60774 | BAIT .60774 |

The continuity cohorts reuse their established roles and provide secondary descriptive contrasts. CAMELYON17 retains the earlier .70097 area against .69021 for BAIT and .71530 for BEMPS. It was not run again on its six outcome patients. MIDOG and CIFAR-10N use recorded responses, while OfficeHome uses the dataset class metadata. The MIDOG panel may include the replayed annotator. [Earlier CAMELYON17 factorial](POOL_SCORING_FACTORIAL_RESULTS.md) · [All outcome and resource rows](evidence/multidomain/curves.csv)

On clean DomainNet, greedy minimax reaches .71264, sequential RIVA .71326, the same-target mean .71734, ordinary mean Fisher .71532, batch EPIG .71593, BEMPS .71838, BADGE .72460 and entropy .72516. The .02269 loss against BAIT occurs in a cohort with real predictive headroom and six natural domains. The capped joint search certifies only 16 of 320 size-four decisions. Greedy and sequential RIVA still trail BAIT within the same cost regime, so unresolved exact solver gaps alone do not explain the result.

On the separate two-seed full-pool 32-vote regime, RIVA records .74111, BAIT .74359, BEMPS .74217, and batch EPIG .73791. The adaptive pool starts at 12,259 unseen actions in both histories. Per-trajectory wall times average 6.69 s for joint RIVA, 6.30 s for BAIT, 1.94 s for BEMPS and 60.15 s for batch EPIG. This resource probe uses a different horizon and a smaller seed count. [Full-pool records](evidence/multidomain/report.json)

In the recorded MIDOG mixed-action probes, both policies spend four units. At the first opening, robust selection purchases three first votes and one repeat and yields .42371 worst-domain balanced accuracy. Mean Fisher buys one first vote, one repeat and one reference and yields .33317. Both finish at .50000 on the second opening. This two-opening diagnostic does not establish an advantage from recorded mixed purchases. [Mixed-action ledger](evidence/multidomain/report.json)

In the separate one-seed DomainNet singleton control, the 16-vote areas are .74275 for RIVA, .74078 for BAIT-style Fisher ranking and .73816 for explicit EER. The run compares the same 16-candidate menus at singleton cadence. The three measured CPU totals are 23.42 s, .38 s and 2.53 s respectively. [Singleton curves](evidence/multidomain/report.json)
