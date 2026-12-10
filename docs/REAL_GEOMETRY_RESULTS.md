# Collective screening on fitted development models

The diagnostic rebuilt the first recorded query per eligible refit from the authorized, hash-verified development replay. CAMELYON17-WILDS, CIFAR-10N and MIDOG 2025 used 30 classifier/channel refits from actual purchase ledgers at budgets 48 and 68. Ten had exhausted their calibration actions. OfficeHome refitted its binary head from 94 archived clean purchases and used three candidate permutations with simulated costs. Candidate affordability was respected, and finite evaluation included the no-partner action. Held-out results did not enter these decisions. [Prior replay protocol](REAL_MODEL_GEOMETRY_RESULTS.md) · [Raw diagnostic](evidence/cps_collective_real.json)

| Geometry | Audited queries | Affordable partners per query | Domains per query | Target checks | Finite deletions | Numerical mixture deletions | Additional rank certificates |
|---|---:|---:|---:|---:|---:|---:|---:|
| CAMELYON17-WILDS | 5 | 10 | 3 | 15 | 10 | 8 | 0 |
| CIFAR-10N | 5 | 10 | 1 | 0 | 0 | 0 | 0 |
| MIDOG 2025 | 10 | 6 or 12 | 7 | 70 | 60 | 59 | 0 |
| OfficeHome | 3 | 6,634–6,746 | 3 | 9 | 6 | 6 | 0 |
| Total | 23 | | | 94 | 76 | 73 | 0 |

Each row counts single-domain deletions against all other domains. Counts do not justify simultaneous removals. The finite and mixture classifications use a numerical tolerance of `10⁻⁸`. Per-candidate full scores are preserved exactly whenever the deleted domain is dominated throughout the pool. The eligible OfficeHome costs were 1, 2 and 3. [Real-model figure](evidence/cps_collective_real.svg)

Three geometry checks had finite deletion and a positive relaxed margin. Two were CAMELYON17 cases with two retained domains. The two-domain theorem rules out a rank-only gap there, so the continuous result differs from the finite pool. The remaining case was MIDOG, seed 43 at budget 48, with finite margin `−0.0038781` and relaxed margin `+0.0020642`. The rank-aware verifier returned undecided, so its continuous rank-constrained status is open. This diagnostic produced zero additional certified real-model deletions. Prior fixed-geometry timing of the existing pairwise method is reported separately. [Prior real-model timing](REAL_MODEL_GEOMETRY_RESULTS.md)

The brief asks whether efficiency improves predictive outcomes. The new certificate produced no demonstrated compute savings in this study. Exact deletion also preserves acquisition choices at a fixed pool and budget. A predictive benefit would require extra affordable searches or information purchases under a shared compute cap. Those experiments were not justified by the observed timings, and no predictive advantage was measured.

```powershell
python scripts/benchmark_cps_collective_real.py --version-one checkpoints/recovered_replay_v1/restored --version-two checkpoints/recovered_cps_v2/restored --officehome checkpoints/officehome_workbench --checkpoint runs/cps_collective_officehome_head.npz --output docs/evidence/cps_collective_real.json
```
