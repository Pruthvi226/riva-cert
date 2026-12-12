# Optional Frank–Wolfe batch optimization

`riva_cert.acquisition.frank_wolfe.optimize_batch` accepts the precision matrix, target matrices, information atoms, integer costs, batch size and price limit. The default calls the existing exact tangent branch-and-bound solver. Set `backend="frank_wolfe"` for the prior validated integer-hull conditional-gradient implementation. The Frank–Wolfe linear oracle supports one or two prices. Its deadline returns a feasible batch, lower bound and absolute gap when certification is incomplete. The default tangent solver runs to its exact tolerance. Neither backend applies expensive global screening by default. [Implementation](../src/riva_cert/acquisition/frank_wolfe.py) · [Regression tests](../tests/test_equal_resource_fw.py)

Both backends minimize `max_d tr(H_d (M + sum_i x_i a_i a_i^T)^-1)` on the same feasible inventory. For the conditional-gradient solver the normalized log-sum-exp is a convex lower approximation to that max, with error at most `tau log(D)`. Its tangent minimized on the integer hull is a node lower bound. A feasible integer batch evaluated under the original max is an upper bound. Established conditional gradients, convex relaxation and branch-and-bound support these steps. This is the repository implementation of a compatible approach. Boscia was a literature comparator. [Hendrych et al.](https://arxiv.org/abs/2208.11010)

| 48-action development backend pilot | Exact branch | Frank–Wolfe |
|---|---:|---:|
| Complete wall median across 12 opening profiles | 209.48 ms | 409.39 ms |
| Certified openings at tolerance 1e-8 | 12/12 | 10/12 |
| Faster complete openings | 9/12 | 3/12 |

Complete wall time includes geometry preparation, solver initialization and solve, direct objective verification and a three-vote batch purchase/re-fit. All budgets were three with one price. The timed-out CIFAR-10N PCA128 gaps were 0.00006814 and 0.00001829 at a one-second solver cap. Every returned best objective was verified by direct inversion. This larger-width throughput result and the previous faster Frank–Wolfe result at 64 candidates on low-dimensional geometries are both retained. Measurements use two openings per dataset and arm. They are descriptive.

The same fitted legacy geometries supplied a matched exhaustive comparison at ranks one and two. All evaluated domain screens preserved the full finite max. Convex-mixture screening removed up to six MIDOG domains. Rank-specific screening found no additional deletion in eight multi-domain profiles. Proof time was 26.6–607.9 ms, against 0.27–18.15 ms for the full vectorized score on the corresponding inventories, before any screened scoring. These timings cover 48 singletons or 1,128 two-item batches. The three-domain CAMELYON17 fit provides too few competing domains for a three-competitor separation. The higher-dimensional active arms and this three-vote optimizer pilot were run unscreened. [Solver timing and certificate ledger](evidence/predictive_headroom/solver_profiles.csv) · [Screening and scoring measurements](evidence/predictive_headroom/screening_profiles.csv) · [Prior complete inventories](COMPLETE_INVENTORY_OPTIMIZATION.md)

![Paired complete batch runtime by dataset and representation](evidence/predictive_headroom/solver_runtime.png)
