# Matched optimality benchmark

Fitted development geometry supplies the same precision, targets and first-vote atoms to every solver. The catalogs contain 100, 1,000, 10,000 or 30,000 sampled feasible batches of sizes one, two or four. The complete lane uses every affordable subset of 18 or 24 atoms reduced to three or five coordinates, with fixed heterogeneous prices. A size-six stress test combines real MIDOG atoms with 24 artificial rank-three targets scaled to equal prior traces.

Each timer includes whitening, solver setup and certificate checks. Training the shared opening and constructing the common catalog precede all solver timers. The four catalog ladders report medians of three runs on one numerical worker. Small complete cases and the constructed fixture have one measurement each. Peak memory is measured per dataset process, and cannot distinguish solvers. Blank counters indicate unavailable observations.

| 30,000 batches | Vectorized exhaustive, ms | Ordinary exchange, ms | Cached exchange, ms |
| --- | ---: | ---: | ---: |
| OfficeHome | 344.8 | 143.6 | 167.1 |
| CAMELYON17 | 316.0 | 125.8 | 145.1 |
| CIFAR-10N | 142.6 | 137.0 | 141.5 |
| MIDOG 2025 | 645.2 | 127.7 | 155.3 |

All real catalogs at this size closed after one restricted solve. Ordinary exchange beat caching on all four and was up to 5.05× faster than vectorized exhaustive scoring. CIFAR-10N has one domain and the timings were close.

On eight complete reduced-width cases, tangent outer approximation and the existing RIVA branch-and-bound certified all eight. The McCormick inverse-information MILP certified the four 18-atom cases and timed out on the four 24-atom cases at 12 seconds. The output preserves bounds reached at timeout. RIVA branch-and-bound beat outer approximation on the four 24-atom cases. On smaller workloads other exact methods can be faster. These are same-objective adaptations of the formulations.

On the constructed 24-domain case, ordinary exchange took 15 passes and 5,692.3 ms. Caching took 743.0 ms, and exhaustive evaluation took 997.8 ms. Caching reduced posterior solves from 150,016 to 10,000 and domain scores from 1,200,384 to 150,144. That is a 7.66× gain over ordinary exchange and 1.34× over exhaustive scoring on this fixture. Successful numerical solves agreed at absolute tolerance 1e-8.

[All bounds, timings and counters](evidence/competitive_release/optimization.csv) · [Runtime figure](evidence/competitive_release/optimization.png) · [Recorded runs](evidence/competitive_release/run_summary.json)
