# Numerical stability and refit agreement

Each scored opening uses shared nested posterior prefixes of 64, 128, 256, 512 and 1,024 draws. The frozen rule selects the smallest draw count with at least 90% full top-set agreement against the 1,024-draw reference in both opening sets. The rule uses score arrays alone. It does not select on realized gains. The top-set tolerance is \(10^{-12}\).

| Draws | Variable mean | Fixed mean | Variable worst | Fixed worst | Fixed max of expected |
|---|---:|---:|---:|---:|---:|
| 64 | 16/32 | 17/32 | 21/32 | 7/32 | 21/32 |
| 128 | 19/32 | 22/32 | 22/32 | 14/32 | 25/32 |
| 256 | 21/32 | 24/32 | 25/32 | 16/32 | 25/32 |
| 512 | 20/32 | 21/32 | 24/32 | 16/32 | 25/32 |

The rule fell back to 1,024 draws because no smaller prefix qualified. Agreement at 1,024 is by construction. The run does not establish convergence beyond that reference. At both 256 and 512 draws the fixed-worst top set agreed in 9 of 16 reused openings and 7 of 16 new openings. Fixing class normalization left substantial Monte Carlo sensitivity, and replacing the response-dependent maximum improved the numerical ranking agreement at the same counts.

Across new openings, median wall time for the shared precision and posterior grid setup plus the selected 1,024-draw prediction and eight score calculations was 1.155 s for CAMELYON17, .429 s for MIDOG, .256 s for CIFAR-10N and .202 s for OfficeHome. This measures a shared diagnostic computation, including comparator loss calculations. The full-refit loop also includes evaluation. The CSV distinguishes setup, predictive matrix products, scoring and total CPU for each grid point. Cohorts ran on the same machine and some wall clocks overlap. [Timing and stability records](evidence/fixed_reference/sample_stability.csv)

Additional MIDOG openings gave a mean within-menu Spearman of −.042 for fixed worst against response-weighted actual refits, compared with +.420 for weighted EPIG. New CIFAR-10N gave +.013 for fixed worst against expected refits and +.218 against realized changes. New CAMELYON17 and OfficeHome had constant realized and expected-refit BA gains, leaving the observed rank unidentifiable. These findings distinguish numerical instability from weak predictive separation and approximate-posterior mismatch. They do not quantify the unique causal share of each. [Refit comparisons](evidence/fixed_reference/paired_results.csv)
