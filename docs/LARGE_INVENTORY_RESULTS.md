# Large-inventory optimization

Two fixed fitted openings per available lane profile the original posterior trace over candidate widths of 32, 128, 512, 2,048 and the complete remaining inventory. Widths exceeding the pool are skipped. Batch sizes are one, four, eight and sixteen. The singleton exhausts the inventory with direct rank-one scores. Joint Frank–Wolfe uses the released bounded integer solver, its feasible incumbent and its lower bound. Every returned selected batch is checked with an independent dense inverse. The numerical gap is in posterior-trace units.

| Opening cohort | Complete first-round inventory | Full inventory size-four certified, out of 2 | Size-four gap range | Search time range, s |
| --- | ---: | ---: | ---: | ---: |
| CAMELYON17 archival | 1,280 | 0 | .000297–.000570 | .27–.33 |
| CAMELYON17 expanded | 6,959 | 0 | .030595–.045696 | .51–.52 |
| MIDOG25 | 6,649 | 0 | .016526–.022575 | .46–.50 |
| CIFAR-10N expanded | 46,288 | 0 | .011187–.011228 | 2.95–3.14 |
| OfficeHome | 8,440 | 0 | .000757–.001023 | .58–.60 |

The .25 s internal allowance excludes work that can precede deadline polling. Consequently it is not an end-to-end deadline, especially when the full pool is scored. Search timings include incumbent and lower-bound construction. Independent inverse verification is timed separately. The preparation column measures full-pool candidate scoring, target and precision construction once per opening across all widths. The trajectory report also measures acquisition and refitting, and reports process peak RSS. The common feature caches are built once. Single-threaded CPU runs share the same Intel i7-13620H and some ran concurrently, so wall time includes contention. These observations do not establish a fixed-compute or computational superiority claim.

The full-pool adaptive comparisons allow each method to choose from all remaining observations in its own history. Every method starts with the same eligible pool and rules. Fixed menus isolate methods from endogenous differences in the remaining identities after a purchase. RIVA did not apply candidate pruning in the full-pool trajectory. Domain-screening costs and exact objective checks were measured separately. [All sizes, inventories, objective values and timing](evidence/original_riva_scaling/optimizer.csv) · [Screening audit](RANK_SUPPORT_LARGE_SCALE_VALIDATION.md)
