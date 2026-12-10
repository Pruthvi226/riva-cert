# Adaptive development purchases

These runs selected new batches, purchased the selected observations through authorized development oracles, and refit before the next round. Each policy had three frozen shortlist seeds, four rounds, and a 16-unit additional annotation budget. Every round used four distinct observations from a label-free shortlist of 16 eligible items. The legacy fixed-state prefix studies remain separate. [Frozen protocol](../configs/cps_final_validation.json) · [Adaptive evidence](evidence/cps_final_adaptive.json)

**OfficeHome.** The binary outcome class is fixed from the initial observed ledger. The clean-label oracle exposes a value after purchase. The three development outcome groups use their archived authorization and no outer held-out domain. Reported Brier is the worst group. Candidate selection can use development target features, so the result describes this fixed development setting.

| Policy | Final mean worst Brier across three shortlist seeds | Median four-round wall time (ms) |
|---|---:|---:|
| Exact full enumeration | 0.018497 | 105.93 |
| Joint spectral exact | 0.018497 | 105.94 |
| Exact tangent branch-and-bound | 0.018497 | 82.85 |
| Robust greedy | 0.018497 | 75.91 |
| Robust beam | 0.018497 | 85.45 |
| Random | 0.018671 | 58.43 |
| Entropy | 0.018513 | 58.31 |
| Mean-domain design | 0.018412 | 74.77 |
| BADGE adaptation | 0.018286 | 61.16 |
| BAIT forward/backward adaptation | 0.018065 | 77.97 |
| Marginal EPIG adaptation | 0.018774 | 75.04 |
| Robust EER adaptation | 0.018307 | 718.93 |

BADGE uses binary pseudo-gradient embeddings and randomized distance-weighted seeding. BAIT uses a binary local Fisher trace criterion with forward/backward selection on the common shortlist. EPIG ranks marginal predictive information from a local Laplace approximation. The robust EER proxy refits two hypothetical binary outcomes and averages worst-group predictive classification error for each singleton, then fills the batch by ranking. These are compatible adaptations, with a shared feature representation, prices and selection inventory. The original DAPA implementation assumes fidelity costs and deployment priorities from a different setting, so there is no matched DAPA result here. [BADGE](https://arxiv.org/abs/1906.03671) · [BAIT](https://arxiv.org/abs/2106.09675) · [EPIG](https://proceedings.mlr.press/v206/bickfordsmith23a.html) · [DAPA provenance](DAPA_SOURCE_RECOVERY.md)

**Archived channel data.** CAMELYON17-WILDS, CIFAR-10N and MIDOG 2025 had 72, 72 and 58 unused vote outcomes available after the starting fit, respectively. The restricted archive does not provide fresh development outcome labels for these new trajectories. The experiments adaptively purchase from known available, previously recorded votes. The oracle hides their values until purchase. Channel reliability is refit after each purchase batch with the initial paid references retained. CAMELYON17 votes are simulated as in the original study, while CIFAR-10N and MIDOG use recorded human observations. These three experiments measure computational agreement and an unlabeled information objective. They supply no new predictive risk estimates. Availability depends on historical purchases and can create selection bias.

At all 12 dataset-seed pairs, the three exact methods selected identical batches at every round. There were 108 policy trajectories and 432 adaptive rounds. The data use one development split per dataset. The three shortlist seeds do not constitute independent domain replications, so the observed differences do not establish statistical or predictive superiority. Raw evidence records every paid amount, fit and planning costs, observed channel error estimates or development Brier, and nonrevealing selection hashes. Process peak was 599,488 KiB. [Adaptive results and fixed-deadline figure](evidence/cps_final_adaptive.svg)

## Equal annotation spend and optimizer deadline

An independent OfficeHome test allowed 50 ms for optimizer output and two batches of eight annotations. It used 20 genuine candidates and three new seeds. The first cooperative-deadline implementation overran its limit due to indivisible screening and search calls. The rerun used the same configuration and an interruptible optimizer subprocess. The parent accepted only results received within the deadline. A common greedy incumbent was available as soon as each worker scored it. Data loading, fitting, matrix construction, worker startup and termination are tracked outside the acceptance interval. [Frozen deadline protocol](../configs/cps_final_planning_budget.json) · [Cooperative run](evidence/cps_final_planning_budget.json) · [Supervised rerun](evidence/cps_final_supervised_budget.json)

| Policy | Finished within the supervisor window, out of six | Last accepted result time (ms) | Final mean worst Brier |
|---|---:|---:|---:|
| Time-limited enumeration | 0 | 16.8–20.6 | 0.018708 |
| Inventory-screened enumeration | 0 | 17.1–18.7 | 0.018708 |
| Beam search | 6 | 28.8–31.7 | 0.018708 |

Every reported batch matched the greedy incumbent. The listed times are the times of the last accepted result, independent of when the parent regained control. A completed dense response arrived after cutoff and was discarded. The two enumeration paths spent about 51–62 ms in dispatch and monitoring before termination. Worker startup had a per-round median of 6.44 s for dense, 6.75 s for inventory and 2.91 s for beam, with the latter including rounds that reused a worker. The experiment matches annotation spend and optimizer-result deadlines, while total end-to-end execution did not fit within 50 ms. It gives no evidence that the new screen enables better learning under a compute budget.
