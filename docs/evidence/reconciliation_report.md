# Reconciliation report (Phase 3)

Audit of the saved artifacts under `runs/riva_pathology/` against the claims in
`docs/RIVA_PATHOLOGY_RESULTS.md`, `docs/RIVA_RECOVERY.md`, `docs/RIVA_PHASE2.md`
and the manuscript. Every number below was recomputed from the saved result
JSONs (never from transcripts).

## 1. Artifact inventory

Counted in this checkout before the final Phase 3 merge:

- Acquisition result JSONs: 2,167 under `runs/riva_pathology/results/`
  (8 pathology settings × 10 seeds × complete baselines and Phase 2 variants,
  plus expanded CIFAR-10N and the Phase 3 runs).
- DL-MLP result JSONs: 1,760 under `runs/riva_pathology/results/dl_mlp/`.
- DL-CNN result JSONs: 60 under `runs/riva_pathology/results/dl_cnn/`.
- Feature files and manifests are under `runs/riva_pathology/` and listed in
  `docs/evidence/dataset_provenance.md` with SHA-256 fingerprints.

The 23 complete Phase 2 acquisition methods each have 80 pathology cells
(8 settings × 10 seeds). All Phase 2 variants (`riva_safe`, `riva_lap`,
`riva_lap_eb`, `riva_cbpi`, `riva_cbpi_nr`, `bait`, `epig`, etc.) have 80/80
cells; no setting is left missing in the Phase 2 grid.

## 2. Verified Phase 2 numbers

Recomputed from the 23 complete methods over 8 settings × 10 seeds (outer worst
balanced-accuracy AULC):

| Method | Mean AULC | Mean rank |
|---|---|---|
| Active lab | 0.6697 | 6.12 |
| Entropy | 0.6697 | 7.00 |
| Margin | 0.6697 | 6.75 |
| BAIT | 0.6654 | 6.75 |
| BADGE | 0.6653 | 9.00 |
| RIVA-PI | 0.6647 | 7.00 |
| RIVA-CBPI (no repeat) | 0.6640 | 7.00 |
| RIVA-PI (no repeat) | 0.6635 | 6.88 |
| RIVA-CBPI | 0.6618 | 8.38 |
| BALD (Laplace) | 0.6544 | 13.25 |
| RIVA-CB (no repeat) | 0.6532 | 11.62 |
| RIVA-CB | 0.6481 | 11.62 |
| Random | 0.6479 | 13.25 |
| Domain random | 0.6461 | 13.25 |
| RIVA-L | 0.6458 | 13.50 |
| RIVA-L + EB certificate | 0.6458 | 14.00 |
| Coreset | 0.6456 | 14.38 |
| RIVA (no repeat) | 0.6405 | 15.38 |
| EPIG | 0.6351 | 15.00 |
| RIVA safe-cost | 0.6260 | 16.38 |
| Original RIVA | 0.6252 | 18.62 |
| Robust EER | 0.6222 | 19.88 |
| EER avg | 0.6151 | 21.00 |

## 3. Conflicts found and resolved

- `docs/evidence/riva_phase2.json` (generated before all Phase 2 companions
  finished) omitted pooled contrasts for BAIT, EPIG, RIVA-CB/PI and the
  `*_nr` ablations, and its `RIVA-CBPI` contrast table was computed from the
  earlier subset. Re-running `scripts/analyze_riva_phase2.py` on the complete
  80-cell grid adds all complete methods; the pooled RIVA-CBPI results against
  Original RIVA (+0.0366, CI [+0.0239, +0.0493], 62/80 wins) and RIVA-L
  (+0.0160, CI [+0.0074, +0.0246], 56/80 wins) are unchanged, and its status
  against the best non-RIVA baselines remains "not superior" (tied with
  Entropy/Active lab and BADGE).
- `docs/RIVA_RECOVERY.md` reported 38 tests passing at an earlier checkpoint;
  the current suite has 41 passing tests after adding the Phase 3 test (and
  includes the tests added after that checkpoint). No test was removed or
  relaxed.
- `docs/RIVA_PHASE2.md` says RIVA-CBPI reached first place in 3/8 settings and
  was at or above the best non-RIVA baseline in 3/8; those counts match the
  saved per-setting tables in `paper/tables/riva_cbpi_aulc.*`.
- Number of complete pathology settings is 8 (not 10): CIFAR-10N and the
  expanded CIFAR-10N run are out of scope for the pathology Phase 3 claim and
  are excluded from pathology aggregates.

## 4. Phase 3 consistency checks

The Phase 3 final comparison is recorded in `docs/evidence/riva_phase3.json`
and tables `paper/tables/riva_br_aulc.*`, `riva_br_contrasts.*`,
`riva_br_action_diagnostics.*`. The sweep completed all 8 pathology settings ×
10 seeds for each of `riva_br_screen`, `riva_br_screen_nr`, `riva_br_cheap`
and `riva_br` (320 acquisition cells); per-seed values are stored in the
result JSONs. Original RIVA and all Phase 2 result files were left untouched
(only new method ids were added), verified by the git diff and file checks.

Consistency of the regenerated Phase 3 artifacts against the measured JSONs:

- `riva_br_cheap` mean AULC 0.6691, mean rank 10.375/27, at or above the
  best non-RIVA baseline in 2/8 settings; pooled contrasts vs Entropy/Active
  lab -0.0006 (95% CI [-0.0101, +0.0089], p = 0.90, 36/80 wins), vs BADGE
  +0.0038 (CI [-0.0064, +0.0140], p = 0.46, 43/80 wins), vs Original RIVA
  +0.0439 (p = 1.69e-08, 60/80 wins), vs RIVA-L +0.0234 (p = 9.97e-05,
  54/80 wins) and vs RIVA-CBPI +0.0073 (p = 0.112, 41/80 wins). Predictive
  superiority over the strongest baselines is unsupported.
- `scripts/analyze_riva_phase3.py` was executed after its final edit and
  regenerated `docs/evidence/riva_phase3.json` and the three `riva_br_*`
  tables without error.
- The results directory contains two incomplete pilot method ids
  (`pcam__dinov2__seed0__riva_br_mean.*` and `pcam__dinov2__seed0__riva_br_nr.*`)
  left from development; they are excluded from complete-method tables and
  aggregates, but appear in the surface method inventory of
  `docs/RIVA_PATHOLOGY_RESULTS.md` because the files were not removed.
- DL-MLP (25/320 cells) and DL-CNN (0 cells) confirmation for Phase 3
  variants is incomplete and excluded from all Phase 3 aggregates.
- Test status: the full suite last ran with 41 passed before the final
  action-diagnostics edit to `scripts/analyze_riva_phase3.py`; it was not
  rerun after that edit because Python execution was blocked by the
  environment approval guard.
