# Frozen sequential benchmark

The protocol and runner were frozen in commit `6453d63` before execution. Three new seeds, four geometries, three pool sizes and eight rounds produced 36 trajectories and 288 rounds. One numerical thread ran on an Intel Core i7-13620H. The frozen cases range from 3 to 6 parameters, rank one to two, four or more domains, and common target support of dimension three in a six-dimensional case. Stable and fast-drift cases change precision and target Gram matrices. All scenarios change candidate factors, and the costs create nested and nonnested affordable sets. Numerical case generation represents controlled perturbation, not a fitted predictive model. [Frozen protocol](../configs/cps_persist_benchmark.json) · [Raw synthetic evidence](evidence/cps_persist_synthetic.json)

| Geometry | Rounds | Replays | Expirations | New proofs | Certified deletions | Finite deletions |
|---|---:|---:|---:|---:|---:|---:|
| Stable | 72 | 189 | 0 | 27 | 216 | 216 |
| Fast drift | 72 | 0 | 30 | 31 | 31 | 136 |
| Rank two | 72 | 126 | 0 | 18 | 144 | 216 |
| Low target rank | 72 | 0 | 0 | 0 | 0 | 216 |
| Total | 288 | 315 | 30 | 76 | 391 | 784 |

The 315 replays ran across refits or perturbations without calling the LP solver. The stable cases that issued a proof kept it through the following seven rounds. The low-target-rank failure occurs because the implementation does not compress common support before the discovery LP. Its outer polytope can have mass outside score-bearing directions. The scope of the mathematical certificate includes such cases when compression is performed exactly. The protocol was held fixed after observing this limitation.

Median total milliseconds across eight rounds at 32,768 nominal candidates. The totals include common geometry construction, whitening and candidate preparation. The full baseline uses the faster total of the dense and chunked variants per trajectory.

| Geometry | Fastest full scoring | Fresh rank proofs | Persistent rank proofs | Fresh / persistent |
|---|---:|---:|---:|---:|
| Stable | 195.58 | 707.35 | 279.96 | 2.53× |
| Fast drift | 197.77 | 580.76 | 593.10 | 0.98× |
| Rank two | 699.96 | 2,497.44 | 1,171.91 | 2.13× |
| Low target rank | 255.35 | 700.15 | 680.96 | 1.03× |

Every persistent run preserved every candidate score and its tie set. Across the 288 rounds it avoided 3,886,127 candidate–domain evaluations. The maximum absolute difference for the legacy API optimum where available was `3.55×10⁻¹⁵`. Exhaustive scoring remained faster in every group by median end-to-end time. Fresh proof construction is the only baseline against which a 2× gain was observed. The relevant comparison includes all implementation overheads for the measured path. Rounded medians above describe this machine and these fixed runs. Measurements ran in a fixed method order and include platform variability. Process peak memory for the harness was 115,092 KiB. No per-method memory reduction was measured. [Runtime and error figures](evidence/cps_persist_synthetic.svg)

The raw artifact also records independent and joint spectral screens, the numerical mixture, finite enumeration, the legacy rank-one joint API, and the nested reuse control. The latter requires identical whitened targets and therefore does not activate in the moving scenarios. Unverified stale caching was analyzed as a cost comparison and is excluded from correctness claims.

```powershell
python scripts/benchmark_cps_persistent.py --output docs/evidence/cps_persist_synthetic.json
```
