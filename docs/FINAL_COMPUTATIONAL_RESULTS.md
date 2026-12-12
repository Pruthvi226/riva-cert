# Final computational results

The common complete-inventory benchmark crossed four inventory widths and eight fitted development geometries. A shared three-coordinate restriction kept inverse-information MILP feasible to profile. Every solver used the same worst-domain posterior trace, exact three-vote cardinality, and cost ceiling of four. Objective and feasibility checks used vectorized exhaustive evaluation.

| Solver | Verified cases of 32 | Timeouts | Median wall at 64 actions |
|---|---:|---:|---:|
| Vectorized exhaustive | 32 | 0 | 190.94 ms |
| Ordinary domain exchange | 32 | 0 | 144.63 ms |
| Cached domain exchange | 32 | 0 | 157.30 ms |
| Tangent outer approximation | 32 | 0 | 11.08 ms |
| Harman–Rosa-style MILP | 7 | 25 | 2,015.70 ms |
| Compatible Frank–Wolfe integer B&B | 32 | 0 | 3.06 ms |
| RIVA tangent B&B | 32 | 0 | 10.96 ms |

Setup includes catalog construction or solver initialization as appropriate. Exhaustive verification is timed as its own comparator. Shared process memory cannot establish method-level memory advantages. Retain all timeout gaps from the source table. A wider-fitted 48-action profile including complete setup, independent verification and refit measured 209 ms median for branch-and-bound and 409 ms for Frank–Wolfe across 12 profiles. The latter completed ten profiles at its declared tolerance. [Complete inventory and gaps](COMPLETE_INVENTORY_OPTIMIZATION.md) · [Fitted backend comparison](FRANK_WOLFE_BACKEND.md)

Checked contrast compression recovered 432 extra deletions on constructed workloads and preserved evaluated optima and ties. The achieved time varied with support dimension and catalog width. In the fitted realistic rank audit it recovered zero extra deletions beyond convex-mixture screening. On the pair-refit diagnostic, Newton used 5.1–10.5% of explicit branch scoring wall time and correlated .951–.997 with scores from exact refits. The approximation's expected outcome rankings suffered weak transfer. [Contrast proof and evidence](FINAL_MATHEMATICAL_CONTRIBUTION.md) · [Rank audit](RANK_BOUNDARY_PRACTICAL_VALIDATION.md) · [Pair timings](JOINT_REFIT_APPROXIMATION.md)
