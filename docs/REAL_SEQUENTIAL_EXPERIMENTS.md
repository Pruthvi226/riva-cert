# Refit trajectories on archived development observations

The replay refits each classifier and annotator channel at nine budget prefixes from 36 to 68, across five archived seeds for each of CAMELYON17-WILDS, CIFAR-10N and MIDOG 2025. It verifies inputs against the provenance in the restored v1 and v2 backups. Only paid observations enter the fit. Query construction uses disjoint development scoring features and actual reference prices, with an active budget derived from the remaining allowance through 68. CAMELYON17 has simulated noisy votes, CIFAR-10N uses the released first vote, and MIDOG uses its archived expert and panel-reference protocol. OfficeHome uses eight actual purchase prefixes from 64 through 92 in the archived clean-label ledger with its recorded single-unit cost. Frozen embeddings and refitted linear heads define each geometry. Held-out labels play no role in the computation. [Replay evidence](evidence/cps_persist_real.json)

| Geometry | Refit prefixes | Affordable queries | Candidates per query | Finite deletions | Joint spectral deletions | Verified rank replays |
|---|---:|---:|---:|---:|---:|---:|
| CAMELYON17-WILDS | 45 | 40 | 2–16 | 40 | 38 | 0 |
| CIFAR-10N | 45 | 40 | 2–16 | 0 | 0 | 0 |
| MIDOG 2025 | 45 | 40 | 7–16 | 160 | 160 | 0 |
| OfficeHome | 8 | 8 | 8,954–8,982 | 8 | 8 | 0 |
| Total | 143 | 128 | | 208 | 206 | 0 |

Counts compare single-target deletions against one fixed common retained set per trajectory. The exhaustive, fresh-proof and persistent computations agreed on every score and tested tie. On CAMELYON17 only two retained domains were available, so the two additional finite deletions cannot imply a rank-only gap over the full norm ball. CIFAR-10N has one domain in this protocol. None of these runs issued a new rank proof. Thus the experiments establish no additional real-model deletion, no usable rank-certificate lifetime and no end-to-end speedup. MIDOG, with up to four fresh candidate proofs per round, showed the clearest screening overhead. The direct spectral comparator already certified all 160 finite deletions against its common retained sets. Process and shared model setup timings are included in the artifact. [Precision, target and deletion figures](evidence/cps_persist_real.svg)

Precision motion over successive queried refits was measurable. Its relative operator-norm range was approximately `0.126–12.23` on CAMELYON17, `0.268–2.34` on CIFAR-10N, `0.0997–4.33` on MIDOG and `0.070–0.220` on OfficeHome. Above one, the symmetric relative precision formula has no positive lower endpoint. The rank proof uses current whitened contrasts instead. The artifact records target changes, matching-action factor changes, nested inventory conditions, train and geometry costs, screen timing, and objective agreement separately.

After the first replay, we added timing around the shared feature loading and model geometry and reran the same configuration. The recorded methodology, seeds, budgets and scoring methods stayed fixed. Dataset wall times in the evidence include running all comparators, while each timed method has a separate entry. [Frozen configuration](../configs/cps_persist_benchmark.json)

The previously unresolved MIDOG seed-43, budget-48 target has a valid continuous rank-one violation of `+0.0020641284`, below the inventory-derived norm cap. Independent rational evaluations give finite margin `−0.0038780837` over all 12 available partners and the no-partner action. The continuous witness therefore cannot be an inventory action. This resolves that case in favor of exact finite screening and explains why a sound norm-ball test cannot issue the deletion. It is a single geometry check. [Witness evidence](evidence/cps_persist_midog_witness.json)

These experiments replay recorded purchases. They do not alter the observations by following each optimizer's decisions. No equal-budget predictive comparison was run because the new method did not support a larger search under a fixed compute limit.

```powershell
python scripts/benchmark_cps_persistent_real.py --version-one checkpoints/recovered_replay_v1/restored --version-two checkpoints/recovered_cps_v2/restored --officehome checkpoints/officehome_workbench --output docs/evidence/cps_persist_real.json
```
