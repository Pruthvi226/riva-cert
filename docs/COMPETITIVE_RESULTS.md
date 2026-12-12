# Competitive benchmark results

The frozen benchmark crossed six geometries, three candidate counts and three seeds for 54 runs. It used one numerical thread on a Core i7-13620H. Each run compares the same generated finite pool under dense scoring, chunked scoring, direct finite collective evaluation, independent and pairwise envelopes, fixed convex mixtures and rank-aware screening. The original and joint CPS APIs were additionally run for rank-one cases. These two APIs start with action factors and have their own setup cost. [Frozen configuration](../configs/cps_collective_rank.json) · [Raw records](evidence/cps_collective_rank.json)

| Geometry (`p`, `k`) | Retained plus target | Analytic relaxed witness | Beyond-mixture certifications | Strict finite deletions |
|---|---:|---:|---:|---:|
| Three-domain example (3, 1) | 4 | 0.225 | 9/9 | 9/9 |
| Signed entries (3, 1) | 13 | 0.020833 | 9/9 | 9/9 |
| Signed entries (5, 2) | 31 | 0.016667 | 9/9 | 9/9 |
| Signed entries (7, 4) | 57 | 0.014286 | 9/9 | 9/9 |
| Rotated anisotropic cap (5, 2) | 31 | 0.010000 | 9/9 | 9/9 |
| Candidate target wins (3, 1) | 4 | 0.025000 | 0/9 | 0/9 |

Independent, pairwise and fixed-mixture methods removed zero target domains across this stress suite. Rank-aware verification removed one per successful run. The nonredundant control yields a positive rank-feasible margin even at `P=0`. The dense and rank-aware scoring output vectors were identical across all 54 runs, with all minimizer sets agreeing at tolerance `10⁻¹⁰`. The largest fixed-query optimal score difference against either original CPS API was `1.78×10⁻¹⁵` across the 27 rank-one runs. No independent synthetic claim is made about general inputs since the positive cases were constructed to expose the gap.

Median milliseconds at 100,000 candidates, excluding shared pool generation. Certificate setup and reduced scoring are separate medians.

| Geometry | Dense | Chunked | Finite collective | Rank certificate | Reduced scoring |
|---|---:|---:|---:|---:|---:|
| Three-domain | 16.72 | 35.00 | 13.15 | 22.98 | 30.98 |
| Signed entries (3, 1) | 31.21 | 37.71 | 32.66 | 23.30 | 31.44 |
| Signed entries (5, 2) | 69.23 | 47.56 | 72.20 | 85.50 | 44.76 |
| Signed entries (7, 4) | 172.45 | 106.73 | 144.67 | 969.44 | 89.56 |
| Rotated anisotropic | 72.66 | 54.60 | 70.09 | 159.52 | 53.92 |
| Candidate target wins | 16.34 | 32.16 | 14.96 | 15.18 | 35.24 |

The new method did not reach a single-use runtime crossover in any tested group. For the largest signed-entry rank-four group, reduced scoring beat chunked scoring by about 17 ms while certificate setup took about 969 ms. A model using those medians would need about 57 reuses at identical geometry to break even. No such reuse protocol was measured. Peak RSS for the whole benchmark process was 209,432 KiB. At 100,000 candidates and 57 domains the dense score table alone occupies 45.6 MB, and the chunked temporary score table occupies about 0.233 MB. Both store the same dense decrement pool. [Benchmark figure](evidence/cps_collective_benchmark.svg)

```powershell
python scripts/benchmark_cps_collective_rank.py --output docs/evidence/cps_collective_rank.json
```
