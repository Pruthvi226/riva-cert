# Complete-inventory optimization

The experiment fits eight development geometries across OfficeHome, MIDOG, CAMELYON17, and CIFAR-10N. Each cohort uses two seeded states and independently ordered candidate draws. OfficeHome's deterministic initial labels give the same fit for both draws. The shared objective is the maximum posterior trace after three purchases, with exactly three selected items, integer prices one and two, and total price at most four. Every combination satisfying those constraints is in the complete catalog. Matrices use the first three fitted coordinates, keeping the inverse-information MILP tractable enough for comparison. This restricts the dimension of the result.

| Solver | Cases certified out of 32 | Timeouts | Median wall time at 64 actions |
| --- | ---: | ---: | ---: |
| Vectorized exhaustive | 32 | 0 | 190.94 ms |
| Ordinary domain exchange | 32 | 0 | 144.63 ms |
| Cached domain exchange | 32 | 0 | 157.30 ms |
| Tangent outer approximation | 32 | 0 | 11.08 ms |
| Harman–Rosa-style inverse-information MILP | 7 | 25 | 2,015.70 ms |
| Frank–Wolfe integer branch-and-bound | 32 | 0 | 3.06 ms |
| RIVA tangent branch-and-bound | 32 | 0 | 10.96 ms |

Catalog solvers pay their catalog-building cost separately at every solve. Implicit solvers pay initialization and run their own feasibility and bound checks. The upstream shared classifier and feature extraction are excluded. Exhaustive verification is independently timed as its own comparator, and the benchmark checks all reported certificates against it. The MILP and Frank–Wolfe routes use a nominal two-second solve limit. Catalog construction and model initialization can add overhead. Gaps at timeout remain in the results. Timing uses fixed hardware and one numerical thread, and varies across fitted geometries rather than repeated timing of identical inputs. The reported process-level memory peak is shared across methods.

The Frank–Wolfe comparator smooths the same minimax objective only to bound it. For domain trace vector (f(x)) with (D) entries, the normalized log-sum-exp (g_	au(x)=	aulog(D^{-1}sum_d e^{f_d(x)/	au})) is convex and bounded above by the true max. A supporting plane at the current fractional iterate provides a valid branch lower bound when minimized over the node's integer-feasible designs. This linear oracle sorts by gradient within each price class and enumerates possible class counts. Every feasible vertex is scored with the original maximum. Bounds are local numerical certificates checked against exhaustive evaluation. This comparator is a compatible implementation of the published Frank–Wolfe branch-and-bound principle. It does not call Boscia. [Published mixed-integer Frank–Wolfe](https://arxiv.org/abs/2208.11010) · [Experimental design study](https://doi.org/10.4230/LIPIcs.SEA.2024.16) · [Harman and Rosa](https://doi.org/10.1016/j.jspi.2024.106200)

[Complete optimization table and gaps](evidence/equal_resource/optimization.csv) · [Runtime plot](evidence/equal_resource/optimization.png)

Two additional MIDOG feasibility cases used 80 actions and 60,632 affordable batches each. The Frank–Wolfe comparator certified in 3.53 and 4.07 ms, while RIVA branch-and-bound took 16.85 and 21.34 ms. The inverse-information MILP timed out with absolute gaps of 2.30e-5 and 8.01e-5. These rows extend the size range while the 64-action table retains its eight-geometry coverage.
