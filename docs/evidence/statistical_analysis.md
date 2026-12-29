# Statistical analysis plan (Phase 3)

## Endpoints

- Primary endpoint: outer worst-domain balanced-accuracy AULC, computed by
  trapezoidal integration of the worst-domain balanced-accuracy curve over the
  matched annotation budgets (15, 40, 80, 160, 320 or the dataset-specific
  checkpoints; see result JSON curves).
- Secondary endpoint: outer robust Brier AULC (lower is better).

## Experimental unit and pairing

The experimental unit is a seed. Seeds 0-9 are matched across all acquisition
methods, encoders and datasets, so every contrast is paired by seed within a
setting (dataset × encoder). Development pilots used seed 0 only; seeds 1-9 are
the confirmatory seeds for the frozen Phase 3 method. Eight pathology settings
are evaluated: CAMELYON17 and expanded / DINOv2 and PHIKON (expanded DINOv2
only), MHIST / DINOv2 and PHIKON, PCam and expanded / DINOv2 and PHIKON
(expanded DINOv2 only): 8 settings × 10 seeds.

## Estimation and uncertainty

For each setting and metric, method means are averaged over seeds. For each
comparison, paired differences `target - baseline` are computed per seed
(reversed sign for the lower-is-better Brier metric so positive always favours
the target). We report the mean paired difference, its standard deviation, the
95% t-distribution confidence interval for the mean, the number of winning
seeds, and the two-sided one-sample t-test p-value against zero. Pooled
contrasts concatenate the paired differences across settings (80 pairs when all
settings are complete). No seed is dropped; missing or failed cells are reported
as missing rather than imputed.

## Multiplicity and interpretation

No hidden test set beyond the locked outer role was constructed for Phase 3.
Multiple comparators are reported descriptively alongside the primary
comparison against the best non-RIVA baseline; p-values are not adjusted for
multiplicity and should be read alongside confidence intervals, per-setting
ranks and effect sizes. A superiority claim requires the predefined
development criterion: positive mean difference versus the best non-RIVA
baseline with a 95% confidence interval excluding zero across the eight
pathology settings. If that criterion fails, the result is reported as a
negative result.

## Reproducibility

- Acquisition runs: `scripts/run_riva_pathology.py experiment ...` with the
  locked config.
- Analysis: `scripts/analyze_riva_phase3.py` (reads saved result JSONs only).
- Evidence: `docs/evidence/riva_phase3.json`; tables:
  `paper/tables/riva_br_aulc.{csv,md,tex}`,
  `paper/tables/riva_br_contrasts.{csv,md,tex}`.
