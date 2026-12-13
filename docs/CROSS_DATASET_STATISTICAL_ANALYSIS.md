# Cross-benchmark statistical analysis

The primary endpoint is the trapezoidal area of worst-domain balanced accuracy at 0, 16, 32, …, 128 additional paid units, divided by 128. Each method starts from the same opening within cohort and seed. Compute the minimum over fixed outcome domains at each checkpoint before integration. Treat classifier histories as paired within cohort and seeds as repeated fits.

Where supported, resample the same independent units within each domain across every history, method and budget. Recompute both class rates and the minimum in each draw. Report paired percentile intervals with Bonferroni adjustment over the 33 planned cell-by-comparator contrasts and record valid draw counts. Domain labels and group memberships stay fixed. Suppress intervals if valid class support falls below 99% of draws. The adjusted quantiles use the outermost bootstrap draws with 2,000 replicates, so the intervals are coarse and conditional. No independent populations are pooled.

Separate observed improvement, statistical support and the practical .01 effect threshold. The cross-benchmark criterion requires at least two independently confirmed benchmark families, the designated BAIT and compatible-control effects, and no supported material adverse effect on another qualified family. This cycle opened zero independent outcomes. Conditional success in one development benchmark could not satisfy the general rule. [Paired estimates](evidence/multidomain/paired_effects.csv) · [Protocol](LARGE_SCALE_RESEARCH_PROTOCOL.md)

| Development scenario | Joint RIVA minus BAIT | Adjusted paired group interval | Valid draws |
| --- | ---: | --- | ---: |
| DomainNet clean | −.02269 | [−.03502, −.01323] | 2,000 |
| DomainNet simulated noisy | −.04580 | [−.06360, −.02694] | 2,000 |
| CIFAR-10N recorded | −.00115 | [−.00258, +.00025] | 2,000 |
| MIDOG25 recorded | −.00609 | Suppressed for class support | 1,941 |
| OfficeHome clean | −.05090 | Suppressed for class support | 1,239 |

Both DomainNet intervals fall below −.01, conditional on the observed development domains and fitted histories. In the clean lane, the minimum domain is Quickdraw throughout the checkpoints. RIVA and BAIT's areas there are .71045 and .73314. RIVA's small leads in Clipart, Painting and Sketch do not compensate under the primary worst-domain functional. [Per-domain areas and pairing](evidence/multidomain/report.json)
