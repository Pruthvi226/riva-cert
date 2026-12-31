# RIVA Phase 4B Protocol — Multi-Channel Pathology Predictive Superiority

Locked 2026-12-30 before any locked outer-split evaluation on branch
`research/pathology-phase4b-mc-superiority`. Configuration: `configs/riva_pathology_phase4b.json`,
SHA-256 `59a45640b7f71126ffe3ed899fb5f297f8ac59f256a2d6119f774406806cd191` (verified before every
locked sweep launch; any change forces a re-lock and a dated amendment note below). Amendment A1
(2026-12-30, before any `cg_*` outer evaluation; CAMELYON17/MHIST/NUCLS settings unchanged) updates
the SHA from `c55dc07d…` and corrects two pre-sweep defects found by the locked staging tests:
`cg_r3`/`cg_r5` first checkpoint `45 → 15` to equal the protocol's 15 initial cheap labels in the
single pool domain, and CrowdGleason outer test excludes the 120 patches from 42 source-split WSIs
that also occur in pool/dev (leakage-safe, deterministic slide hashing).
Prior methods (`Original RIVA`, `riva_lap`, `riva_br_cheap`, `riva_br_cal`, and all Phase 1–4
results) are kept semantically identical. This protocol supersedes the Option B gate set of the
same document (git history preserves it) and keeps its dataset/method specifications.

## 1. Phase 4 failure being addressed (measured)

Phase 4 multi-channel (`docs/RIVA_PHASE4_MULTICHANNEL_RESULTS.md`) failed all four gates for four
measured reasons: (1) cheap accuracy 81.2–95.4% at 5–10x lower cost starved every adaptive policy
of expert queries (97.6–100% cheap spend); (2) MIDOG 2025 was degenerate (0.470–0.498 worst-domain
BA, dropped from primary claims); (3) CAMELYON17 with 10 seeds could not resolve +0.0055–0.0097
outer leads; (4) NuCLS real non-pathologist data was unavailable (blocked host). This programme
fixes (1) via asymmetric-noise + real multi-tier datasets, (3) via 25 seeds, and (4) via
CrowdGleason/SICAPv2 (Zenodo) and NuCLS provenance documentation.

## 2. Question and estimand

Does `riva_br_cal_v2` achieve statistically supported superiority over all four baseline classes
(best cheap-only, best expert-only, `entropy_routed(_nc)`, `active_lab(_nc)`) on **outer
worst-domain balanced-accuracy AULC** in multi-channel histopathology annotation at equal total
annotation cost?

Primary metric: worst-domain balanced accuracy (BA) of the argmax decision rule on held-out outer
domains, integrated as AULC (trapezoidal over checkpoint budgets) per seed, averaged over 25
independent seeds. Paired contrasts use cluster bootstrap over evaluation groups (patches' WSI /
slide groups, B = 2000) with 95% percentile CIs and Holm-adjusted one-sided p-values.

## 3. Dataset suite, provenance and splits

1. **CrowdGleason + SICAPv2** (`cg_r3`, `cg_r5`; PHIKON features of 224x224 colour-normalized
   patches) — Primary #1, real trainee-vs-expert multi-tier noise + external shift.
   - Source: Zenodo record 14178894 (CC BY 4.0), López-Pérez et al., *Computer Methods and
     Programs in Biomedicine* 257:108472 (2024). Files md5-verified at staging:
     `Annotations.zip` 7dc40c92..., `NormalizedPatches.zip` 74ebb5ce...,
     `NormalizedSICAPv2.zip` 61be0679..., `NormalizedSICAPv2_Annotations.zip` 0cbd8583....
   - Manifest (`runs/riva_pathology_phase4b/data/crowdgleason/`): pool = CrowdGleason train
     (13,824 patches, 742 WSIs; oracle truth = majority vote `MV >= 1`), dev-eval = CrowdGleason
     val (2,327 patches, 100 WSIs; same truth rule; used for channel-accuracy estimation and
     RIVA's worst-domain risk vectors), outer = CrowdGleason curated test patches from WSIs
     disjoint from pool/dev (2,806 patches, 190 WSIs; 120 patches from 42 source-split WSIs
     overlapping pool/dev excluded for leakage safety; oracle truth = expert-consensus
     `ground truth` column, never queried) **plus** SICAPv2 external test (2,122 patches,
     31 slides; truth = one-hot G4|G5|G4C binary, strictly external, zero WSI overlap).
     Domains: 0 = CrowdGleason, 1 = SICAPv2 (the shifted domain). Slide group IDs are stable
     63-bit BLAKE2b digests.
   - Channels (`panel_votes`): cheap = one binarized trainee marker grade (`markerX >= 1`),
     sampled per query from the patch's marker votes (mean 2.2 markers/patch, 7 annotators);
     expert/reference = oracle truth (tpr = tnr = 1) billed at cost 3 (`_r3`) or 5 (`_r5`).
   - **Documented truth proxy:** pool/dev reference observations use the trainee majority vote
     (`MV >= 1`) because no expert labels exist there; outer test truth is expert-consensus and
     strictly held out from all queries and calibration. Outer test rows are never eligible for
     acquisition; val rows are never eligible for outer evaluation.
   - Budgets [45, 93, 141, 237, 429] (`_r3`) and [45, 95, 145, 245, 445] (`_r5`), initial
     15 cheap labels (domain 0), cheap cost 1.
2. **CAMELYON17-WILDS asymmetric** (`camelyon17_r3`, `camelyon17_r4`; DINOv2 embeddings, PCA-64)
   — Primary #2, controlled multi-hospital x asymmetric noise. Patient/hospital-held-out roles
   from the leakage-audited Phase 4 manifest: inner pool domains {0, 3, 4}, dev role domain
   subset {0, 3, 4} (1,200 items), outer test domains {1, 2} (3,400 items, never queried).
   Asymmetric conditional cheap noise: in-domain majority-support cells tpr 0.60 with tnr
   0.88/0.85; shifted hospital domain 3 tpr 0.56/tnr 0.60; outer domains tpr 0.57/tnr 0.62.
   Reference channel noiseless (tpr = tnr = 1) at cost 3 (`_r3`) or 4 (`_r4`), cheap cost 1.
   Budgets [45, 93, 141, 237, 429], initial 15 cheap/domain.
3. **NuCLS multi-rater** (`nucls_r3`, `nucls_r5`; PHIKON features of 96x96 nucleus crops from the
   official NuCLS Evaluation set) — Secondary, real non-pathologist-vs-pathologist error.
   - Provenance: GigaDB dataset 102207 (DOI 10.5524/102207, GigaScience 2022, CC0; also
     https://sites.google.com/view/nucls/multi-rater): multi-rater sets (40,028 / 19,881 / 37,434
     annotations over the same FOVs) provide raw per-annotator votes, EM-inferred NP-labels and
     EM-inferred P-truth; NP annotations are not pathologist-corrected.
   - Truth = majority binary vote of held-out pathologists JP.4–JP.6 + SP.1–SP.3; cheap = majority
     binary vote of NP.1–NP.29; expert = majority binary vote of JP.1–JP.3 (disjoint raters).
     Slide-level domains: outer {0: TCGA-A1-A0SP, 3: TCGA-C8-A12V}, dev {1: TCGA-A7-A0DA},
     pool {2: TCGA-AR-A1AR, 4: TCGA-E2-A158}; groups = FOVs, disjoint across roles.
   - **Documented limitation (unchanged from Option B):** uncommon-class positives are rare
     (7/363 pool, 4/257 dev, 27/472 outer), making NuCLS real but underpowered. NuCLS results are
     reported transparently but **excluded from the gate set** (Gate 2 accepts CrowdGleason as
     the real-human-noise dataset). No superiority claim may cite NuCLS.
4. **MHIST** (`mhist_r3`, `mhist_r5`; PHIKON features) — Supplementary consistency check with
   Phase 4. Cheap = binarized 7-pathologist majority at cost 1 with per-vote observation via
   `mhist_votes` (max 7 votes); expert = oracle truth at cost 3 (`_r3`) or 5 (`_r5`). Budgets
   [15, 51, 87, 156, 294] (`_r3`) and [15, 50, 85, 155, 295] (`_r5`), initial 15.
5. **MIDOG 2025**: excluded from all primary claims (Phase 4 degeneracy); re-inclusion requires a
   dev sanity check exceeding 0.65 worst-domain BA at full budget with an upgraded backbone.

**Budget-grid rule (learned failure mode):** every checkpoint budget gap must be divisible by the
expert channel cost, otherwise expert-only policies deadlock (`no affordable action`). All locked
budgets above satisfy this (MHIST `_r3` uses 51/87/156/294 instead of Phase 4's 50/85/155/295).

## 4. Methods (18, identical seeds/splits/embeddings/budgets)

Cheap-only: `random_cheap`, `entropy_cheap`, `badge_cheap`, `bait_cheap`.
Expert-only: `random_expert`, `entropy_expert`, `badge_expert`, `bait_expert`.
Multi-channel: `entropy_routed`, `entropy_routed_nc`, `active_lab`, `active_lab_nc`, `bait_channel`.
RIVA controls/candidate: `riva` (Original), `riva_lap` (RIVA-L), `riva_br_cheap`, `riva_br_cal`
(Phase 4), `riva_br_cal_v2` (Phase 4B candidate).

Every query (cheap vote, expert reference, any calibration pair) is billed to the same cost
ledger; all methods spend exactly the same checkpoint budget sequence (`budget checkpoint
overshoot` and undershoot assertions in the runner). `_nc` comparators receive the identical
forward noise-corrected refit as `riva_br_cal_v2`, so any v2 gain is attributable to RIVA's
minimax acquisition and channel allocation, not noise-robust training alone.

## 5. `riva_br_cal_v2` specification (frozen; unchanged from Option B)

- **Channel calibration:** Dirichlet-shrunk class/domain-conditional confusion matrices
  `M_hat_{k,d}(obs=o)` estimated by EM-style soft responsibilities over all observed cheap labels
  (hierarchical shrinkage: class prior 6, domain prior 4, confidence prior 16). Paired expert
  audits alone are selection-biased and are not used as hard counts.
- **Refit:** Laplace-approximated logistic regression on the forward noise-corrected likelihood
  `P(obs | x,k,d) = sum_y M_hat_{k,d}(obs | y) P_theta(y|x)`; clean expert observations enter as
  one-hot likelihoods; calibration recomputed after each acquisition step.
- **Acquisition:** RIVA-BR exact branch-posterior expected error reduction with worst-domain risk
  weighting (`worst_domain_beta = 4.0`), per-item calibrated effective observation matrices,
  paired-expert-only rule, affordable-action fallback.
- **Decision rule:** class-balanced prior-corrected threshold (worst-domain balanced accuracy
  target). Dev-only tuning record: `calibration_confidence_prior = 16` selected on seeds 0–4 dev
  splits only; no outer-split metric used for tuning.

## 6. Development sanity gates (before locked outer sweeps)

- **CAMELYON17 (measured 2026-12-30 from the locked 25-seed artifacts, dev curves + acquisition
  traces):** `riva_br_cal_v2` dev AULC 0.7749 (`_r3`) / 0.7763 (`_r4`) vs `riva_br_cheap` 0.7350
  (+0.0399/+0.0413) and `riva_br_cal` 0.7027/0.7191 (+0.0722/+0.0572) — passes. Expert cost share
  0.235 [0.133, 0.350] (`_r3`) / 0.210 [0.131, 0.308] (`_r4`) — inside 15–50%. Expert-query
  enrichment: shifted-domain rate 0.301 vs 0.185 availability (`_r3`), 0.302 vs 0.219 (`_r4`);
  minority-class rate 0.402 vs 0.293 (`_r3`), 0.412 vs 0.282 (`_r4`) — passes.
- **CrowdGleason (required before its locked sweep):** on dev splits only, `riva_br_cal_v2` must
  (a) allocate 15–50% of budget to expert queries, (b) beat `riva_br_cheap` and `riva_br_cal` on
  dev worst-domain BA AULC, and (c) concentrate expert queries on the shifted external domain
  (domain 1) and minority class above availability. Failure = explicit negative report for that
  dataset; the sweep may still run but gates cannot pass without it.
- **CrowdGleason dev gate measured 2026-12-30 (seeds 0–4, `cg_r3`, dev splits only, before the
  outer sweep finished): FAIL.** `riva_br_cal_v2` dev AULC 0.5334 vs `riva_br_cheap` 0.5883 and
  `riva_br_cal` 0.5827 — (b) fails. Expert cost share 0.348 — (a) passes. Minority-class expert
  rate 0.174 vs 0.423 availability — (c) fails. The CrowdGleason pool contains a single domain
  (domain 0), so the domain-1 enrichment part of (c) is not measurable on dev. Per the rule
  above, CrowdGleason is an explicit negative and cannot satisfy the Phase 4B gates; its locked
  outer sweep is reported for completeness only.

## 7. Pre-registered acceptance gates (Multi-Channel Pathology Predictive Superiority)

Primary settings: `camelyon17_r3`, `camelyon17_r4`, `cg_r3`, `cg_r5`. Supplementary: `mhist_r3`,
`mhist_r5` (reported, not gated). Reported-only: `nucls_r3`, `nucls_r5` (underpowered, excluded
per §3.3). Declare **Multi-Channel Pathology Predictive Superiority** if and only if:

1. **Beats all baseline classes:** on a passing setting, outer worst-domain BA AULC of
   `riva_br_cal_v2` beats the best cheap-only, best expert-only, `entropy_routed(_nc)` and
   `active_lab(_nc)` with 95% cluster-bootstrap CI strictly > 0 and Holm-adjusted one-sided
   p < 0.05.
2. **Cross-dataset real + shift consistency:** Gate 1 passes on at least **two** primary
   datasets, including at least one real human multi-tier-noise dataset (`cg_r3` or `cg_r5`) and
   at least one multi-hospital shift dataset (`camelyon17_r3` or `camelyon17_r4`).
3. **Active multi-channel verification:** on each passing setting, expert cost share within
   10%–60% and higher expert targeting on minority/shifted pool strata than `entropy_routed(_nc)`.
4. **Cost-ratio & source stability:** positive mean delta at both cost ratios per passing dataset
   pair (`_r3` and `_r5`/`_r4`), and no statistically significant degradation (Holm p < 0.05) on
   dev/source domains.

Failure of any gate yields an explicit negative verdict; no post-hoc gate changes.

## 8. Execution and reporting

Commands (CPU; threads pinned to 1 per worker; frozen config):

```
.venv/bin/python scripts/prepare_riva_phase4b_multichannel.py      # CrowdGleason + SICAPv2 staging (md5-verified)
RIVA_TORCH_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python scripts/run_riva_pathology.py experiment \
  --config configs/riva_pathology_phase4b.json --datasets <settings> --workers 6
```

All runs are CPU (no GPU used anywhere in this programme; wall-clock per cell is recorded in each
result JSON). Results are read only from generated JSON/NPZ artifacts by
`scripts/analyze_riva_phase4b.py`, which writes `docs/evidence/riva_phase4b_multichannel.json`,
`paper/tables/riva_p4b_*` and `paper/figures/riva_p4b_*`. All numbers in
`docs/RIVA_PHASE4B_RESULTS.md` are derived from those artifacts; `docs/CLAIMS_LEDGER.md` is
updated with the gate verdict either way.
