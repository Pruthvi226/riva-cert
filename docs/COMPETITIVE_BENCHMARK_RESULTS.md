# Competitive joint-screening benchmark

The frozen protocol used three seeds, four queries per seed and two budget settings on one CPU thread. The rank-one suite covers 100 to 250,000 candidates and four to 64 domains across deliberately correlated, shared-direction, isotropic, separated and near-parallel geometries. Rank-one comparators include vectorized and chunked exhaustive search, the original streaming and batched screens, and the existing partial-domain cascade with and without the independent spectral envelope. The batch suite uses actual update ranks up to 16 and includes the independent trace and spectral caps. The enumerated case also evaluates finite pointwise dominance by computing all domain values. That comparator is the direct fixed-anchor realization of the generic prior-art rule. [Frozen configuration](../configs/cps_joint_dominance.json) · [Timing and agreement evidence](evidence/cps_joint_dominance.json)

| Selected setting | Fastest comparator (ms) | Joint (ms) | Query speedup | Speedup including setup across 4 queries | Median domains independent → joint |
|---|---:|---:|---:|---:|---:|
| Correlated, rank 1, 100,000 candidates, 16 domains | 30.09 streaming | 15.98 | 1.88× | 1.12× | 16 → 1 |
| Correlated, rank 1, 250,000 candidates, 8 domains | 48.36 streaming | 29.57 | 1.64× | 1.10× | 8 → 1 |
| Correlated, rank 4, 3,000 batches, 8 domains | 27.66 chunked exhaustive | 12.72 | 2.18× | 1.96× | 8 → 1 |
| Enumerated, rank 4, 495 batches, 8 domains | 4.94 dense exhaustive | 4.16 | 1.19× | 1.17× | 8 → 1 |
| Correlated, rank 1, 1,000 candidates, 64 domains | 4.58 cascade | 14.82 | 0.31× | 0.45× | 64 → 1 |
| Near-parallel, rank 1, 10,000 candidates, 4 domains | 6.05 chunked exhaustive | 7.75 | 0.78× | 0.85× | 3 → 3 |

The joint method matched the exhaustive selected index in **192 of 192** queries. The maximum audited objective difference was about `4.44×10⁻¹⁶`. Batch winner audits used a full posterior solve outside selection timing. Query medians include certificate construction. The reported amortization charges the common setup to four queries for both methods. The fastest comparator is chosen per setting from the measured exact alternatives, excluding the approximate modes. The peak memory of approximately 447 MiB is for the entire run containing all methods. It supplies a resource bound for this experiment, with no method-specific memory comparison.

For the enumerated four-action problem, the direct finite-anchor comparator retained a median of one domain, as did the spectral method. The direct check first scored all eligible candidate–domain combinations and took 5.47 ms versus 4.16 ms for joint screening. Dense search was stronger than the direct scenario check at 4.94 ms.

Both nonzero epsilon settings recovered the exact index on all 60 batch queries. The largest observed regret divided by its certificate was approximately `1.17×10⁻¹⁴`, consistent with roundoff. On these cases the extra approximation did not demonstrate a meaningful advantage over exact joint screening. [Approximation proof](CERTIFIED_APPROXIMATION.md)

No published system for the same fixed posterior objective and candidate interface was available in the reviewed work. The table compares algorithms at equal precision and candidate sets and does not rank unrelated design objectives. The trials share a host, generators and several queries per seed. The medians are descriptive, with no inferential claim about other hardware or domains. [Figure](../paper/figures/cps_joint_dominance.png)

## Reproduction

```text
python scripts/benchmark_cps_joint_dominance.py --output runs/cps_joint_dominance.json --summary runs/cps_joint_dominance_summary.json
python scripts/benchmark_cps_joint_real.py --version-two checkpoints/recovered_cps_v2/restored --version-one checkpoints/recovered_replay_v1/restored --output runs/cps_joint_real.json
python scripts/benchmark_cps_officehome_geometry.py --joint --workspace checkpoints/officehome_workbench --checkpoint checkpoints/cps_domain_envelope/officehome_binary_joint.npz --output runs/cps_joint_officehome.json
```

Use the pinned scientific environment and verified development checkpoints. [Artifact recovery](ARTIFACT_RECOVERY.md) · [Complete comparator table](../paper/tables/cps_joint_dominance.csv)
