# RIVA Phase 4B Protocol — Asymmetric Multi-Channel Predictive Superiority (Option B)

Locked 2026-12-30 before any locked outer-split evaluation on branch
`research/pathology-phase4b-asymmetric-mc`. Configuration: `configs/riva_pathology_phase4b.json`.
Prior methods (`Original RIVA`, `riva_lap`, `riva_br_cheap`, `riva_br_cal`, and all Phase 3/4
results) are kept semantically identical.

## 1. Question and estimand

Does a noise-aware, channel-calibrated RIVA variant (`riva_br_cal_v2`) achieve statistically
supported superiority over all four baseline classes (best cheap-only, best expert-only,
`entropy_routed(_nc)`, `active_lab(_nc)`) on **outer worst-domain balanced-accuracy AULC**
in asymmetric multi-channel histopathology annotation, at equal total annotation cost?

Primary metric: worst-domain balanced accuracy (BA) of the argmax decision rule on held-out
outer domains (hospitals for CAMELYON17; slides for NuCLS), integrated as area under the
budget curve (AULC, trapezoidal over checkpoint budgets) on each seed, averaged over 25
independent seeds. Paired contrasts use cluster bootstrap over evaluation groups (FOVs) with
95% percentile CIs and Holm-adjusted p-values.

## 2. Datasets and strict splits

1. **`CAMELYON17-WILDS`** (`camelyon17_r3`, `camelyon17_r4`; DINOv2 embeddings, PCA-64):
   patient/hospital-held-out roles from the leakage-audited Phase 4 manifest: inner pool domains
   {0, 3, 4}, dev role domain subset {0, 3, 4} (1200 items), outer test domains {1, 2} (3400
   items, never queried). Budgets [45, 93, 141, 237, 429], initial 15 cheap/domain.
   - Asymmetric conditional cheap noise: in-domain majority-support cells (domains 0, 4) have
     tpr 0.60 with tnr 0.88/0.85; shifted hospital domain 3 has tpr 0.56, tnr 0.60; outer
     domains 1, 2 (never queried) have tpr 0.57, tnr 0.62. Class 1 (tumour) is the minority.
   - Reference channel is noiseless (tpr = tnr = 1.0) at cost 3 (`_r3`) or 4 (`_r4`) vs cheap cost 1.
2. **`NuCLS` multi-rater** (`nucls_r3`, `nucls_r5`; PHIKON features of 96x96 anchor-image nucleus
   crops; `datasets/nucls_multirater/eval_ptruth.csv` + 53 anchor PNGs from the official NuCLS
   Evaluation set):
   - Truth label = majority binary vote (uncommon {plasma_cell, macrophage, vascular_endothelium,
     neutrophil, mitotic_figure, apoptotic_body} vs common {tumor, fibroblast, lymphocyte}) of
     **held-out pathologists JP.4–JP.6 and SP.1–SP.3** (>= 2 class votes required, n = 914).
   - Cheap channel = majority binary vote of real non-pathologist annotators NP.1–NP.29.
   - Expert channel = majority binary vote of **JP.1–JP.3** only, strictly disjoint in rater
     identity from the evaluation reference; missing votes default to 0.
   - Slide-level domains (5 slides, sorted): outer = {0: TCGA-A1-A0SP, 3: TCGA-C8-A12V},
     dev = {1: TCGA-A7-A0DA}, pool = {2: TCGA-AR-A1AR, 4: TCGA-E2-A158}. Slide-disjoint across
     roles; groups are FOVs and are checked to be disjoint across pool, dev and outer.
   - Budgets [30, 60, 120, 180], initial 15/domain (2 pool domains = 30 total, matching the first budget), cheap cost 1, expert cost 3 (`_r3`) or 5 (`_r5`).
   - **Documented limitation:** under the strictly held-out pathologist reference, uncommon-class
     positives are rare (7/363 pool, 4/257 dev, 27/472 outer). The NuCLS test is therefore a real
     but underpowered secondary benchmark; this is reported, not hidden.
   - Four evaluation rows have no matching anchor image (missing `ANCHFOV` for E2 FOV left-56337)
     and are excluded; anchor matching uses max IoU between the fovname box and same-slide
     anchor image box; crop centers are the absolute nucleus box center scaled into image pixels.

## 3. Methods (18, identical seeds/splits/embeddings/budgets)

Cheap-only: `random_cheap`, `entropy_cheap`, `badge_cheap`, `bait_cheap`.
Expert-only: `random_expert`, `entropy_expert`, `badge_expert`, `bait_expert`.
Multi-channel: `entropy_routed`, `entropy_routed_nc`, `active_lab`, `active_lab_nc`, `bait_channel`.
RIVA controls/candidate: `riva` (Original), `riva_lap` (RIVA-L), `riva_br_cheap`, `riva_br_cal`
(Phase 4), `riva_br_cal_v2` (Phase 4B candidate).

Every query (cheap vote, expert reference, any calibration pair) is billed to the same cost
ledger; all methods must spend exactly the same checkpoint budget sequence.

## 4. `riva_br_cal_v2` specification (frozen)

- **Channel calibration:** Dirichlet-shrunk class/domain-conditional confusion matrices
  `M_hat_{k,d}(obs=o)` estimated by EM-style soft responsibilities `q_i = softmax(x_i w)` over
  **all observed cheap labels** (hierarchical shrinkage: class prior 6 toward dev-pool global
  channel matrix, domain prior 4 toward class prior, confidence prior 16 toward the uninformative
  matrix for scoring). Paired expert audits alone are selection-biased by active acquisition and
  are therefore not used as hard counts. The same calibration + forward-corrected refit is given
  to `entropy_routed_nc` and `active_lab_nc` so any gain is attributable to RIVA acquisition and
  channel allocation.
- **Refit:** Laplace-approximated logistic regression on the forward noise-corrected likelihood
  `P(obs | x,k,d) = sum_y M_hat_{k,d}(obs | y) P_theta(y|x)`; clean expert observations enter as
  one-hot likelihoods. Calibration is recomputed after each acquisition step.
- **Acquisition:** RIVA-BR exact branch-posterior expected error reduction with worst-domain
  risk weighting (`worst_domain_beta = 4.0`) over dev groups, per-item calibrated effective
  observation matrices, paired-expert-only rule (`paired_expert_only = true`), and affordable
  action fallback when the posterior is saturated.
- **Decision rule:** class-balanced prior-corrected threshold at the empirical class prior
  (`_balanced_decision_weights`) applied to v2's checkpoint evaluation, instantiating the
  class-balanced target aligned with worst-domain balanced accuracy.
- **Dev-only tuning record:** calibration_confidence_prior = 16 was selected on seeds 0–4 dev
  splits only (dev AULC 0.772/0.772, expert cost share mean 0.236/0.200, range 0.131–0.329)
  versus 4 (dev AULC 0.769/0.785, share 0.154) and 8. No outer-split metric was used for tuning.

## 5. Pre-registered acceptance gates (Option B)

Declare Asymmetric Multi-Channel Predictive Superiority if and only if `riva_br_cal_v2` passes
all four gates on locked outer splits:

1. **Beats all baseline classes:** outer worst-domain BA AULC beats the best cheap-only, best
   expert-only, `entropy_routed(_nc)` and `active_lab(_nc)` baselines per dataset with 95%
   cluster-bootstrap CI strictly > 0 and Holm-adjusted p < 0.05 (one-sided in the favorable
   direction, computed on paired seed-level/group-level values as in Phase 4 analysis).
2. **Dual-dataset consistency:** Gate 1 passes on **both** CAMELYON17 and NuCLS.
3. **Active multi-channel verification:** expert cost share in 10%–60% on locked outer runs and
   higher expert targeting on minority/shifted pool samples than `entropy_routed` (per-domain
   expert-query rate compared on shifted/minority domains).
4. **Cost-ratio & source stability:** positive mean delta at both cost ratios per dataset and no
   statistically significant degradation (Holm p < 0.05) on dev/source domains.

Failure of any gate yields an explicit negative verdict; no post-hoc gate changes.

## 6. Execution

Commands (CPU, 12 workers; frozen config):

```
.venv/bin/python scripts/prepare_riva_phase4b.py --config configs/riva_pathology_phase4b.json
RIVA_TORCH_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python scripts/run_riva_pathology.py experiment \
  --config configs/riva_pathology_phase4b.json --datasets camelyon17_r3 camelyon17_r4 \
  --seeds 0 1 2 ... 24 --methods <18 methods> --workers 12 --force
```
(repeated for `nucls_r3 nucls_r5`). Results are read only from generated JSON/NPZ artifacts by
`scripts/analyze_riva_phase4b.py`, which writes `docs/evidence/riva_phase4b.json`,
`paper/tables/riva_p4b_*` and `paper/figures/riva_p4b_*`. All numbers in
`docs/RIVA_PHASE4B_RESULTS.md` are derived from those artifacts.
