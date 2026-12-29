# RIVA Pathology Final Research Report (Phase 3)

Repository: https://github.com/Pruthvi226/riva-cert
Branch: `research/pathology-phase3-superiority`
Date: 29 December 2026 UTC

Authors: Vijaya J, Annam Hema Kumar, Panduga Pruthvi Raj, Eapu Rohit

## 1. What was implemented

- Preserved Original RIVA and every earlier variant unchanged.
- Added an isolated Phase 3 extension in `scripts/run_riva_pathology.py`:
  RIVA-BR (balanced-risk Bayes acquisition), which optimizes the
  posterior-integrated worst-domain class-balanced Brier risk reduction using
  full-pool linearized screening, direct Laplace branch re-scoring and exact
  top-k branch refits (`riva_br`, `riva_br_screen`, `riva_br_screen_nr`,
  `riva_br_cheap`, plus recorded ablations `riva_br_probit`, `riva_br_unbal`,
  `riva_br_short`).
- Frozen primary method from seed-0 development pilots: `riva_br_cheap`
  (cheap-channel gating of the direct-screened RIVA-BR objective).
- Added `scripts/analyze_riva_phase3.py`, generating
  `docs/evidence/riva_phase3.json`, `paper/tables/riva_br_aulc.*`,
  `riva_br_contrasts.*`, and `riva_br_action_diagnostics.*`.
- Documented the method, derivation, complexity, assumptions and limitations
  in `docs/RIVA_PHASE3.md`; added evidence documents under `docs/evidence/`.
- Appended a Phase 3 regression test to `tests/test_research_splits.py`.

## 2. What was reproduced

- Frozen-feature, matched-budget acquisition benchmark over 8 pathology
  settings (CAMELYON17, CAMELYON17 expanded, MHIST, PCam, PCam expanded;
  DINOv2/PHIKON encoders where available) × 10 seeds × 23 complete Phase 2
  methods. Re-running `scripts/analyze_riva_phase2.py` reproduces the Phase 2
  RIVA-CBPI contrasts: +0.0366 over Original RIVA (95% CI [+0.0239, +0.0493],
  p=1.7e-07, 62/80 wins) and +0.0160 over RIVA-L (95% CI [+0.0074, +0.0246],
  p=3.8e-04, 56/80 wins).
- Verified ambiguity/conflict checks in `docs/evidence/reconciliation_report.md`:
  23 complete Phase 2 methods each have 80/80 pathology cells; Original RIVA
  mean rank 12.125/16 common methods; certificate certified zero steps on all
  pathology runs.
- Dataset provenance and SHA-256 manifest fingerprints in
  `docs/evidence/dataset_provenance.md`; config fingerprint
  `2262b583bdbfbd684afa843162bcd5ee37cdf15ca68797e969aec918da5f57bc`.

## 3. What was changed

- Only additive Phase 3 code/config dispatch and analysis/export mappings.
- All 320 acquisition cells for the four RIVA-BR variants completed across the
  8 frozen pathology settings × 10 seeds.
- Regenerated `paper/tables/*`, `paper/figures/riva_acquisition_aulc.*`,
  `paper/figures/riva_gap_to_best_baseline.*`, and
  `docs/RIVA_PATHOLOGY_RESULTS.md` from the saved result artifacts.
- Updated `docs/CLAIMS_LEDGER.md`, `docs/COMPLETION_MATRIX.md`,
  `docs/UPGRADE_PLAN.md`, `README.md`, and the manuscript.
- Original RIVA and all earlier result JSONs remain unchanged.

## 4. What failed

- **Superiority criterion failed.** The frozen primary method
  `riva_br_cheap` achieved mean outer worst balanced-accuracy AULC 0.6691
  (mean rank 10.375/27) versus 0.6697 for Entropy and Active lab. The pooled
  paired difference favorability to `riva_br_cheap` was -0.0006 (95% CI
  [-0.0101, +0.0089], p=0.90, 36/80 wins): statistically tied with the strong
  baselines. It beat the best non-RIVA baseline in only 2/8 settings
  (CAMELYON17 expanded/DINOv2 +0.0094; MHIST/DINOv2 +0.0156). The predefined
  development criterion (positive mean difference vs best non-RIVA baseline
  with 95% CI excluding zero) was not met.
- **Ablation result.** `riva_br` had the highest overall mean AULC among the
  Phase 3 variants (0.6716) but was still tied with Entropy/Active lab
  (+0.0019, 95% CI [-0.0071, +0.0109], p=0.677, 39/80 wins) and is not a
  statistically supported superiority result. `riva_br_screen` (0.6691) and
  `riva_br_screen_nr` (0.6688) were also tied with the baselines.
- **DL-MLP for Phase 3 variants completed without superiority.** All 320
  cells (4 variants x 8 settings x 10 seeds) completed. `riva_br_cheap` mean
  outer worst balanced-accuracy AULC was 0.6728, mean rank 5.25/23, at or above
  the best baseline in 2/8 settings; pooled contrast vs Entropy/Active lab
  +0.0084 (95% CI [-0.0005, +0.0172], p=0.063, 45/80 wins), vs BADGE +0.0160
  (p=0.00047, 51/80 wins), vs Original RIVA +0.0553 (p=1.66e-13, 68/80 wins),
  vs RIVA-CBPI +0.0084 (p=0.0468, 46/80 wins). DL-CNN was not run for Phase 3.
- **Certificate remained ineffective.** No pathology run certified a step
  (`all_certified_steps=0`); the simultaneous LCB certificate remains
  statistically vacuous at benchmark budgets.

## 5. What improved

- `riva_br_cheap` significantly improved over Original RIVA (+0.0439, 95% CI
  [+0.0300, +0.0578], p=1.69e-08, 60/80 wins) and over RIVA-L (+0.0234, 95% CI
  [+0.0120, +0.0347], p=9.97e-05, 54/80 wins), and was positive over
  RIVA-CBPI (+0.0073, 95% CI [-0.0017, +0.0164], p=0.112, 41/80 wins,
  not significant).
- Cheap-channel gating eliminated reference spending (`reference_share=0.0`)
  and raised unique-item rate to 0.9215 (vs 0.3312 unique and 0.3063 reference
  share for Original RIVA), with mean runtime 62.0s per run versus 120.2s for
  Original RIVA (Entropy 8.6s).
- Per-setting `riva_br_cheap` reached rank 2/27 on MHIST/DINOv2 (0.6897 vs best
  BADGE 0.6741), rank 3/27 on CAMELYON17-expanded/DINOv2 (0.7067 vs Active lab
  0.6973), and rank 5/27 on MHIST/PHIKON (0.5279 vs EPIG 0.5366).

## 6. What did not improve / open limitations

- No statistically supported superiority over Entropy, Active lab, BADGE, BAIT
  or the best per-setting baseline; mean rank 10.375/27.
- `riva_br_cheap` lost to Original RIVA on CAMELYON17/PHIKON (0.5407 vs
  0.5895) and to RIVA-L on CAMELYON17/PHIKON, PCam/DINOv2, PCam/PHIKON and
  PCam-expanded/DINOv2; the cheap-channel assumption fails when reference
  labels carry uniquely useful information.
- Frozen linear head/features only; nonlinear fine-tuned encoders and the
  DL-CNN grid for Phase 3 remain open (Phase 3 DL-MLP is complete at 320/320
  cells).

## 7. Reproduction commands

```bash
# acquisition sweep (one setting/seed/method per invocation; results checkpoint per JSON)
.venv/bin/python scripts/run_riva_pathology.py experiment \
  --datasets pcam --encoders dinov2 --seeds 0 --methods riva_br_cheap
.venv/bin/python scripts/run_riva_pathology.py summarize
.venv/bin/python scripts/analyze_riva_phase2.py
.venv/bin/python scripts/analyze_riva_phase3.py
.venv/bin/python scripts/export_riva_pathology_results.py
.venv/bin/python -m pytest -q
```

## 8. Checks and evidence

- Full test suite before the final analysis-script edit: `.venv/bin/python -m
  pytest -q` → 41 passed. Narrow Phase 3 test also passed (`-k phase3` → 1
  passed). **Not rerun after the last edits** (action-diagnostics extension to
  `scripts/analyze_riva_phase3.py` and documentation updates) because the
  approval window for destructive commands timed out and further command
  execution was halted.
- Analysis output: `scripts/analyze_riva_phase3.py` wrote 8 settings and 468
  contrast rows to `docs/evidence/riva_phase3.json`; export wrote 245
  acquisition rows, 177 DL-MLP rows, 20 DL-CNN rows, 836 primary contrast rows,
  2210 budget rows, 245 certificate rows, 593 per-domain rows, 245 action rows
  and 836 uncertainty rows, with `docs/RIVA_PATHOLOGY_RESULTS.md` regenerated.
- All measured claims are derived from saved result JSONs and listed in
  `docs/evidence/claims_ledger.md`.
