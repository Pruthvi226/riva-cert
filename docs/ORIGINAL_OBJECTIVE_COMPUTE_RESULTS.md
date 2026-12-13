# Compute under the original objective

At two matched expanded openings, compare the existing exhaustive catalog, tangent branch-and-bound, spectral-screened tangent branch, greedy minimax, and compatible Frank–Wolfe integer backend. All use the same posterior trace, constraints and candidate atoms. Independent dense inversion checks each returned objective. The width-24 and width-32 complete catalogs contain 10,626 and 35,960 feasible batches. The verified branch optima match the catalogs in all four opening-width cases. The greedy choices reach the catalog optimum in these four cases as well, with no general exactness certificate.

| Full inventory, 6,959 candidates | Search time, s | Verified numerical gap |
| --- | ---: | ---: |
| Greedy minimax | .378–.385 | Unavailable |
| Frank–Wolfe | .423–.444 | .03898–.04110 |

The .25 second Frank–Wolfe allowance is checked during search. An internal iteration can overrun it. The result still returns a feasible incumbent and a lower bound. Widths 128, 512 and 2,048 retain their measured gaps in the profile. Exact tangent search is limited to the tractable widths. Spectral screening removes two of the three domains in each small opening profile, and the selected full objective remains exact. There are only two possible retained domains per deletion here, so the three-retained-domain gap cannot arise in this three-domain cohort. The fitted contrast support is all 129 coordinates. The existing verified compression routine has no structural dimension to remove. Screening time is included in search time. [Solver profiles and gaps](evidence/information_quality/solver_profiles.csv)

## Matched annotation expenditure

At width 24, all four optimizers complete sixteen batches and obtain the same .75183 area. On two openings, mean wall time is 3.32 s for greedy, 3.26 s for tangent branch, 3.29 s for screened branch and 4.82 s for Frank–Wolfe. Tangent branch and screened branch certify all 32 batches per method. Frank–Wolfe certifies 28 of 32. Selection and refit are measured separately. The large common target calculation dominates wall time in this setup. The compute replay compares existing RIVA solvers. The published controls were run in the equal-annotation factorial, so it provides no equal-compute superiority claim against BAIT or BEMPS. [Measured resource breakdown](evidence/information_quality/report.json)

## Matched computation

All methods start from the same paid model and face the same first menu. At .5 process-CPU seconds, greedy, tangent and screened branch each complete eight added votes in both histories. Frank–Wolfe completes eight and four. At 1.5 seconds, the vote counts are 28 and 28 for greedy, 32 and 28 for branch, 28 and 28 for screened branch, and 24 and 16 for Frank–Wolfe. Report the last completed model at each budget, including its actual cost and prediction metrics. The per-trajectory clock includes preparation, candidate scoring, search, verification, purchases and refit. The common cold setup takes 6.13 process seconds in the two-history compute job and is accounted separately. Evaluation is timed in trajectory wall time. BLAS runs single-threaded and concurrent jobs can affect wall-clock durations. These histories do not establish a predictive gain from faster search. [Completed model updates](evidence/information_quality/equal_compute.csv)

An isolated Sherman–Morrison timing retains the exact greedy selection order in all eight fixed-opening cases. The maximum inverse error against direct inversion is 4.7e-15. At width 32 the two median times decline from about 5.4 ms to 3.1–3.2 ms. At full width they decline from 300–310 ms to 293–303 ms, where vectorized scoring dominates. These timings exclude target construction and model refitting. This is a check of numerical reuse within existing greedy minimax.

The run exposed a deadline edge case in the existing Frank–Wolfe heap. Reinserting a timed-out node with the latest child ticket could break ordering on tied bounds. The fix preserves the popped node's own ticket, with no change to the objective or search rule. All factorial, cap and compute runs were repeated after the fix. The regression and complete suite pass. [Timeout regression](../tests/test_equal_resource_fw.py)
