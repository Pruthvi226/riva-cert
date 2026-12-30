# RIVA Phase 4 Multi-Channel Pathology Protocol (Pre-Registered)

Locked before the formal Phase 4 multi-channel sweep on 2026-12-29 (UTC).
No outer-split result from the locked sweep was inspected before this file was written; a single-seed runtime smoke test (`midog25_r5`, 4 methods) was run only to verify execution and its outputs were deleted before the sweep.

- Branch: `research/pathology-phase4-superiority`
- Config: `configs/riva_pathology_phase4_multichannel.json`
  - SHA-256: `30cdc0df30d262d2ced8e599bf2f8e30cebc1ed4d9e4454e49c0b755b2ba560d`
- Pipeline: `scripts/run_riva_pathology.py`
  - SHA-256: `d7e3cbd26d811db5051c4f64c9cbafc43ad32577cde96065bea01e31a8f73a15`
- Seeds: `0..9` (all methods paired on the same seed, same shared initial labelled set, same feature extraction, same PCA fit).

## 1. Scope and frozen candidate

Primary pathology scope only (OfficeHome and CIFAR-10N excluded). Earlier methods are untouched and mandatory controls: `riva` (Original RIVA), `riva_lap` (RIVA-L), `riva_br_cheap` (Phase 3 single-channel reference). The frozen Phase 4 candidate is `riva_br_cal` (uncalibrated multi-channel `riva_br_mc` plus per-item hierarchical Dirichlet-shrunk channel calibration from paid cheap/reference pairs). No threshold or parameter is tuned after this lock.

## 2. Settings and multi-channel economics

Every query (cheap, reference, and the shared initial seed) is billed to the same total budget for all methods. Cheap and reference costs come from the locked config.

| Setting | Dataset / base | Cheap channel (cost) | Reference channel (cost) | Inner dev domains | Outer test domains | Shifted domain | Minority class | Budget grid |
|---|---|---|---|---|---|---|---|---|
| `midog25_r5` | MIDOG 2025 Track 2 (base `midog25`, Phikon) | real panel single vote, max 2 votes (1) | panel consensus label (5) | 0,1,2,3,4 | 5,6 | 4 (human breast) | 1 | 25, 75, 125, 225, 425 |
| `midog25_r10` | same | same (1) | panel consensus label (10) | 0..4 | 5,6 | 4 | 1 | same |
| `camelyon17_r5` | CAMELYON17-WILDS (base `camelyon17`, DINOv2) | class/domain-conditional synthetic noise (1, max 1) | clean label (5) | 0,3,4 | 1,2 | 3 | 1 | 45, 95, 145, 245, 445 |
| `camelyon17_r10` | same | same (1) | clean label (10) | 0,3,4 | 1,2 | 3 | 1 | same |
| `mhist_r5` | MHIST (base `mhist`, Phikon) | derived single pathologist vote from 7-rater agreement counts (1, max 7) | 7-rater consensus (5) | 0 | 0 (separate role-2 items) | 0 | 1 | 15, 50, 85, 155, 295 |
| `mhist_r7` | same | same (1) | consensus (7) | 0 | 0 | 0 | 1 | same |

Cost ratios: `midog25` 1:5 and 1:10; `camelyon17` 1:5 and 1:10; `mhist` 1:5 and 1:7.

## 3. Methods (22, locked)

- Cheap-only baselines: `random_cheap`, `entropy_cheap`, `margin_cheap`, `badge_cheap`, `bald_cheap`, `bait_cheap`, `epig_cheap`, `riva_br_cheap`.
- Expert-only baselines: `random_expert`, `entropy_expert`, `margin_expert`, `badge_expert`, `bald_expert`, `bait_expert`, `epig_expert`.
- Routed baseline: `entropy_routed` with locked thresholds `entropy_threshold=0.60`, `reliability_threshold=0.55`.

  ```json
  {"routed": {"entropy_threshold": 0.60, "reliability_threshold": 0.55}}
  ```

- Multi-channel baselines: `active_lab` (ActiveLab on channel-aware evidence), `bait_channel` (BAIT with channel-aware prediction and cost), plus `riva_br_mc`, `riva_br_cal`, and controls `riva`, `riva_lap`.

All policies share the same channel transition model, channel-conditional evidence updates, and cost table. `riva` and `riva_lap` are applied unchanged on top of the multi-channel action table; `riva_br_cheap` is constrained to the cheap channel as the single-channel reference.

## 4. Metrics

- **Primary:** outer worst-domain balanced-accuracy AULC over the budget grid (trapezoid on normalized budget, as in Phase 3), per setting and seed; paired by seed across methods.
- **Cost-efficiency:** budget required to first reach outer worst-domain balanced-accuracy milestones 0.55, 0.60, 0.65, 0.70 (linear interpolation between budget checkpoints; "not reached" reported when the last budget is below the milestone).
- **Channel allocation:** cheap vs expert share of total spent cost at each budget; fraction of reference queries on minority-class items and on shifted-domain items (from acquisition logs); empirical accuracy of acquired cheap observations against ground-truth labels.
- **Secondary:** mean-domain balanced accuracy, worst-domain AUROC, worst-domain macro-F1, worst-domain Brier, ECE, dev/source-domain balanced accuracy (diagnostic), runtime (`wall_seconds`). Peak memory was not instrumented and is reported as not measured.
- **Diagnostics:** certified-step/fallback counts; cost-to-target curves; per-seed paired differences.

## 5. Statistical inference and gates

Paired differences vs the strongest non-RIVA baseline in each class, per setting:

1. Best cheap-only (highest mean outer worst-domain BA AULC among cheap-only baselines, selected per setting).
2. Best expert-only.
3. `entropy_routed`.
4. `active_lab`.

Cluster bootstrap: 2000 paired resamples (seed 20261228) of slide/patient clusters stratified by outer domain, recomputing per-domain balanced accuracy from the stored cluster sufficient statistics (`correct0`, `correct1`, `n0`, `n1`) at every budget, taking the worst domain per resample, and integrating across the budget grid. 95% percentile CIs on the paired AULC difference. Two-sided bootstrap p-value `2*min(P(Δ*≤0), P(Δ*≥0))`; Holm-Bonferroni adjustment within the four class comparisons of each setting. Seed-level paired t-test p-values are reported as a secondary check.

**Gate declaration (`riva_br_cal` is declared superior only if all hold):**
1. **Beats every baseline class:** for the frozen candidate, the mean paired ΔAULC vs each of the four class representatives has 95% cluster-bootstrap CI lower bound > 0 and Holm-adjusted bootstrap p < 0.05, on the locked outer splits.
2. **Real-noise + domain-shift consistency:** statistically supported gains on at least two primary datasets, including at least one with real human multi-rater noise (`MHIST` or `NuCLS`) and at least one with multi-hospital/scanner shift (`CAMELYON17` or `MIDOG 2025`).
3. **Cost-ratio robustness:** superiority or non-inferiority across at least two cost ratios (the two settings of a dataset).
4. **No source degradation:** no statistically significant loss on source hospitals. Because the inner domains supply model fitting/dev use and no separate held-out source split exists in this design, Gate 4 is evaluated diagnostically on dev inner-domain balanced-accuracy AULC (cluster bootstrap over `dev_clusters`) and flagged as diagnostic, not an independent source test.

If any gate fails, report the exact regime boundaries and do not tune on outer splits.

## 6. Documented limitations / deviations

- **NuCLS** is unavailable (Dropbox content host blocked); it is excluded and MHIST is the real multi-rater dataset.
- On real multi-rater datasets (MHIST, MIDOG 2025), the outer evaluation label is derived from the same recorded rater panel that supplies the cheap channel (consensus/majority); verifier-independent ground truth cannot be constructed from the released files. This panel-overlap limitation is reported and no claim of strict rater-independence is made for those labels. CAMELYON17 evaluation labels are the original clean dataset labels, independent of the injected synthetic cheap noise.
- MIDOG 2025 cheap channel uses recorded per-item expert votes (2-3 available per item; max 2 cheap votes); MHIST cheap votes are derived from agreement counts (`vote_count` of 7 raters).
- The shifted-domain definition for MIDOG is domain 4 (the single human inner domain, vs canine source domains 0-3); CAMELYON17 shifted domain is center 3; MHIST single-domain uses domain 0 for all items.
- **Erratum (post-lock, 29 Dec 2026):** the locked config specifies the DINOv2 encoder for CAMELYON17 settings and Phikon for MIDOG 2025/MHIST. The table above was corrected from a Phikon label to DINOv2; no config, method, budget or analysis choice changed (config and code hashes above remain identical).
- Peak memory is not instrumented; peak memory is reported as not measured.
- No development-split-only rerun was performed for the dev-tuned calibration thresholds because the calibration tables are fit online from paid pairs and use fixed Dirichlet priors (class 6, domain 4) already set in the locked code.

## 7. Deliverables

- `docs/RIVA_PHASE4_MULTICHANNEL_PROTOCOL.md` (this file)
- `configs/riva_pathology_phase4_multichannel.json`
- `runs/riva_pathology_phase4_mc/results/*.json` / `*.npz` (6 settings × 10 seeds × 22 methods = 1320 cells)
- `scripts/analyze_riva_phase4_multichannel.py`
- `docs/evidence/riva_phase4_multichannel.json`
- `docs/RIVA_PHASE4_MULTICHANNEL_RESULTS.md`
- `paper/tables/riva_p4_mc_*` (CSV/Markdown/LaTeX)
- `paper/figures/riva_p4_mc_*` (PNG/PDF)
- Updated `docs/CLAIMS_LEDGER.md`
- Leakage, budget-accounting and unit tests in `tests/test_phase4_multichannel.py`, full `pytest -q`.
