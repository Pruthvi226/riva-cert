# External acquisition comparison

The second lane ran 88 trajectories on the same cohort partitions, seeds, initial annotations, binary head and prices as the factorial. Within each seed and expenditure all 11 methods faced the same four fresh items and one reserved repeat. Each item could appear at most once as a new option or as a reserved repeat. A repeat was eligible from the common paid opening. This gives an identical available menu independently of prior selections. It limits the study to sequential single-item allocation with one repeat option and excludes new references in the comparison lane.

| Method | CAMELYON17 Brier | MIDOG Brier | Implementation at 36 units |
| --- | ---: | ---: | --- |
| Information | 0.415793 | 0.196016 | Existing RIVA worst-domain trace on the common menu |
| Risk | 0.526529 | 0.196426 | Existing one-step Brier with exact conditional refits |
| Random | 0.505940 | 0.197198 | Uniform action from the identical menu |
| Entropy | 0.467790 | 0.196407 | Entropy of the available response |
| BADGE-style | 0.454309 | 0.199353 | Singleton pseudo-gradient-norm adaptation. No batch clustering. [Official BADGE](https://github.com/JordanAsh/badge) |
| BAIT-style | 0.436515 | 0.195162 | Channel-weighted Fisher trace with singleton updates. No forward-backward batch search. [BAIT paper](https://papers.neurips.cc/paper_files/paper/2021/hash/4afe044911ed2c247005912512ace23b-Abstract.html) |
| EPIG-style | 0.414720 | 0.199470 | Laplace predictive mutual information with the shared target features and response channels. [EPIG paper](https://proceedings.mlr.press/v206/bickfordsmith23a.html) |
| BEMPS-style | 0.419369 | 0.200464 | Laplace Brier proper-score analogue without the published batch-diversity procedure. [BEMPS code](https://github.com/davidtw999/BEMPS) |
| Expected Error Reduction | 0.508958 | 0.193935 | Two exact response-conditioned refits, scored by mean posterior classification error. [Roy and McCallum](https://www.cs.cmu.edu/~roni/active-learning/papers/roy-mccallum-icml-2001.pdf) |
| ActiveLab | 0.457883 | 0.199854 | Official Cleanlab 2.7.1 scoring function with the common classifier and response slots. Some openings triggered warnings about a missing class in estimated consensus, with finite scores. [ActiveLab](https://arxiv.org/abs/2301.11856) |
| Re-Active impact analogue | 0.490972 | 0.195638 | Local expected reduction in item ambiguity, after first or repeat annotator response. Unit weight and a single vote substitute for the published model-wide impact weighting and candidate label sets. [Lin, Mausam and Weld](https://doi.org/10.1609/AAAI.V30I1.10315) |

ActiveLab uses the published implementation of its acquisition scorer. The original neural backbones, posterior samplers, batch objectives, and end-to-end experiments for the other methods were not reproduced in this shared binary-head replay. No canonical published numbers are presented as matched results. EPIG-style gave the lowest mean Brier on simulated CAMELYON17, while Expected Error Reduction did on MIDOG. That MIDOG rank did not imply useful atypical recall. [All metrics and runtime](evidence/final_consolidation/endpoints.csv) · [Paired estimates](evidence/final_consolidation/report.json)

## Prospective refit and margin comparisons

The new matched menus include random, entropy, BADGE, BAIT, EPIG, weighted EPIG, BEMPS, MEZL, ActiveLab and CBAL. EPIG and weighted EPIG keep their prior shared-head implementations and established target sampling and draw configurations. The weighted EPIG and MEZL arms share the 1,024-draw posterior and noisy observation likelihood. Exact hypothetical refits use the same fixed-reference predictive loss as Newton and supply the tractable EER reference. Legacy, balanced, original decision and fixed-reference RIVA were measured in both iterations. CSW-AL remains a literature comparator because no faithful public implementation compatible with the common response menu was available. [Baseline compatibility](CSW_AL_COMPARISON.md) · [Weighted EPIG](https://arxiv.org/html/2604.11995) · [Full paired evidence](evidence/refit_approximation/paired_actions.csv)
