# Published batch comparisons at equal vote cost

The common protocol evaluated every feasible pair for the enumerative policies, and offered the full 16-item inventory to BADGE and all singleton-based adaptations. Initial paid evidence, prediction heads, scoring references, grouping and evaluation thresholds were shared. Every selected pair consumed two charged votes. The sequential entropy control conditions on the first purchased response, refits, then scores the remaining candidates. Its expected result integrates that contingent policy over both first responses. [Paired results](evidence/pair_complementarity/paired_results.csv)

| Reference or control | Objective used in the replay | Scope |
|---|---|---|
| BatchBALD | $I(R_a,R_b;\theta)$ | Evaluate the functional on the shared finite posterior and enumerate pairs. The original greedy search, model and dropout posterior are outside this run. |
| BAIT | Minimize mean target Fisher trace after adding both information atoms | Finite uniform domain mixture, observed noisy-response information and exact catalog optimization replace the published acquisition search. |
| BADGE | Two-center gradient embedding seeding | Binary pseudo-label gradient from the shared head, with the largest norm first and squared-distance sampling second. |
| EPIG and ParBaLS | $\mathbb{E}_{X_*}I(Y_*;R_a,R_b\mid X_*)$ | Equal domain target sampling of at most 16 scoring rows per domain. Integrate all four responses under the finite posterior. ParBaLS estimates conditional increments with partial batch-label sampling. Its official search and end-to-end implementation were outside this replay. |
| MEZL and expected error reduction | Minimize expected target zero-one error after both votes. Further controls minimize fixed-reference mean or worst balanced loss over explicit branch refits. | Ordinary Bayes zero-one risk uses the same target draw as EPIG. The domain-robust variant uses all scoring rows and a fixed class denominator. |
| ActiveLab | Sum of two official-scoring singleton priorities | Opening classifier, exact scores and the shape of the available votes follow the existing adapter. The batched top-two wrapper is a local adaptation. |
| Existing RIVA | Worst-domain trace with squared prediction gradient after both information atoms | Exact complete pair catalog. |
| Other matched controls | Seeded uniform pair, sum of opening response entropies, and top two exact singleton fixed-reference EER scores | Identical vote costs. Sequential refitting is reported separately. |

Sources for the implemented functionals and adaptations. [BatchBALD](https://arxiv.org/abs/1906.08158) · [BAIT](https://proceedings.neurips.cc/paper/2021/hash/4afe044911ed2c247005912512ace23b-Abstract.html) · [BADGE](https://arxiv.org/abs/1906.03671) · [EPIG](https://proceedings.mlr.press/v206/bickfordsmith23a.html) · [Hu and Mussmann, current ParBaLS preprint](https://arxiv.org/html/2510.09877) · [Expected error reduction](https://arxiv.org/html/2211.09283) · [ActiveLab](https://arxiv.org/abs/2301.11856)

| Two-vote policy | CAMELYON17 | MIDOG25 | CIFAR-10N | OfficeHome |
|---|---:|---:|---:|---:|
| BatchBALD | .00185 | −.02657 | .00219 | .00399 |
| BAIT | .01930 | −.02141 | .00424 | .00599 |
| BADGE | .02550 | −.01024 | .00381 | .00399 |
| Batch EPIG | .02774 | −.01805 | −.00119 | .00499 |
| Batch MEZL | −.07887 | −.01138 | .00441 | .00449 |
| ActiveLab | .02774 | −.01163 | .00356 | .00649 |
| Existing joint RIVA | .01930 | −.01038 | .00424 | .00599 |
| Random | .01460 | −.00006 | .00206 | .00299 |
| Entropy | .02774 | −.01977 | .00375 | .00499 |
| Top two exact singleton scores | .02774 | −.00168 | .00016 | .00499 |
| Exact joint mean | .02774 | −.02048 | .00332 | .00649 |
| Exact joint worst | .02774 | −.01038 | .00332 | .00649 |
| Newton joint mean | .02774 | −.02048 | .00356 | .00549 |
| Newton joint worst | .02774 | −.01053 | .00356 | .00499 |
| Sequential entropy | .02528 | −.01977 | .00356 | .00649 |

Values are mean realized changes in worst-domain balanced accuracy. CAMELYON17 includes two openings and each other cohort includes three. The paired Newton-minus-strongest-published differences were .00000 and .00000 in CAMELYON17, .00000, +.02567 and −.02655 in MIDOG, −.00773, +.00113 and +.00405 in CIFAR-10N, and −.00449, .00000 and .00000 in OfficeHome. Comparators were identified descriptively within each cohort. Openings reuse grouped outcome units. The small number and shared patients, specimens or images preclude independent-opening tests. These observed differences do not establish independent patient or specimen effects.

The aggregate external/batch-control scoring clocks were 261.79, 8.70, 1.58 and .77 wall seconds by cohort in table order. CAMELYON17 constructs dense trace targets. Its profile crossed the CPU cap after the second opening had started. Separate shared, approximate, exact and sequential diagnostic clocks appear in the evidence. The sequential diagnostic clock charges two first-response branch refits for enumeration, and the final pair refit belongs to the same explicit inventory clock as the other policies. Per-method external throughput equivalence remains unmeasured. [Timing and gate record](evidence/pair_complementarity/report.json)
