# RIVA pathology benchmark results

Supporting report generated from measured run artifacts. Values are means over seeds; AULC is the area under the learning curve on the fixed outer evaluation domains. Higher balanced accuracy and AUROC are better; lower Brier is better.

## Provenance and coverage

- Configuration: `configs/riva_pathology.json` (SHA-256 `2262b583bdbfbd684afa843162bcd5ee37cdf15ca68797e969aec918da5f57bc`).
- Summary artifact: `runs/riva_pathology/results/summary.json` (SHA-256 `e60178bbcc14a79e17fc169d7aab17733d12fc7f1db29737f19c2f07b3693263`).
- Acquisition cells: 2450 result files across 10 settings (up to 10 seeds per method).
- DL-MLP cells: 1770 result files across 10 settings (up to 10 seeds per method).
- DL-CNN cells: 60 result files across 4 datasets (up to 3 seeds per method).
- DL-CNN provenance: local CPU rerun under the locked configuration (`runs/riva_pathology/results/dl_cnn/`); the Kaggle kernel output host remained blocked by the workspace network allowlist.
- Compact evidence export: `docs/evidence/riva_pathology_2026_12_29.json`. Full tables: `paper/tables/riva_*.csv/.md/.tex`.

## Experimental design

| Dataset | Encoders | Inner domains | Outer domains | Budgets | Annotation channel |
|---|---|---|---|---|---|
| CAMELYON17 | PHIKON, DINOv2 | [0, 3, 4] | [1, 2] | [45, 90, 180, 360, 720] | synthetic |
| MHIST | PHIKON, DINOv2 | [0] | [0] | [15, 40, 80, 160, 320] | mhist_votes |
| PCam | DINOv2, PHIKON | [0] | [0] | [15, 40, 80, 160, 320] | clean |
| CIFAR-10N | DINOv2, PHIKON | [0] | [0] | [15, 40, 80, 160, 320] | cifar_human |
| CAMELYON17 (expanded) | DINOv2 | [0, 3, 4] | [1, 2] | [45, 90, 180, 360, 720] | synthetic |
| PCam (expanded) | DINOv2 | [0] | [0] | [15, 40, 80, 160, 320] | clean |

Acquisition surface methods (32): Random, Domain random, Entropy, Margin, Coreset, BADGE, BALD (Laplace), Active lab, EER avg, Robust EER, RIVA, RIVA (no repeat), RIVA safe-cost, RIVA-L (Laplace branch), RIVA-L + EB cert, BAIT (V-optimal), EPIG, RIVA-CB (balanced risk), RIVA-PI (posterior risk), RIVA-CBPI (balanced posterior risk), RIVA-CB (no repeat), RIVA-PI (no repeat), RIVA-CBPI (no repeat), RIVA-BR, RIVA-BR (cheap channel), RIVA-BR (direct screen), RIVA-BR (direct screen, no repeat), riva_br_mean, riva_br_nr, RIVA-BR (probit), RIVA-BR (shortlist), RIVA-BR (unbalanced).
Deep-learning heads: DL-MLP uses the frozen features with a 128-unit hidden layer; DL-CNN trains a ResNet-18 end-to-end at 96 px for 6 epochs with methods Random, Entropy, Active lab, Robust EER, RIVA.

## Acquisition results

| Setting | Seeds | RIVA AULC | Best non-RIVA baseline | Best AULC | RIVA - best | RIVA rank |
|---|---|---|---|---|---|---|
| CAMELYON17 / PHIKON | 10 | 0.5895 | BADGE | 0.5812 | 0.0083 | 1/27 |
| CAMELYON17 / DINOv2 | 10 | 0.6371 | BADGE | 0.7196 | -0.0824 | 23/27 |
| MHIST / PHIKON | 10 | 0.5027 | EPIG | 0.5366 | -0.0340 | 25/27 |
| MHIST / DINOv2 | 10 | 0.6239 | BADGE | 0.6741 | -0.0502 | 24/27 |
| PCam / DINOv2 | 10 | 0.6876 | Entropy | 0.7504 | -0.0628 | 28/32 |
| PCam / PHIKON | 10 | 0.6727 | BAIT (V-optimal) | 0.7077 | -0.0350 | 24/27 |
| CIFAR-10N / DINOv2 | 10 | 0.9095 | Entropy | 0.9640 | -0.0545 | 10/12 |
| CIFAR-10N / PHIKON | 10 | 0.5782 | Coreset | 0.6155 | -0.0374 | 10/12 |
| CAMELYON17 (expanded) / DINOv2 | 10 | 0.6008 | Entropy | 0.6973 | -0.0966 | 26/27 |
| PCam (expanded) / DINOv2 | 10 | 0.6874 | BAIT (V-optimal) | 0.7571 | -0.0697 | 25/27 |

Full per-method acquisition table: `paper/tables/riva_acquisition_aulc.csv` (Markdown: `riva_acquisition_aulc.md`, LaTeX: `riva_acquisition_aulc.tex`). Budget curves: `paper/tables/riva_budget_curves.csv`. Figure: `paper/figures/riva_acquisition_aulc.png`.

### Paired contrasts versus RIVA

Favourable differences are RIVA minus baseline for balanced accuracy and AUROC, and baseline minus RIVA for Brier (positive favours RIVA). Paired p-values are two-sided paired t-tests over seeds.

| Setting | Baseline | Outer worst BAcc delta (wins/n) | p | Outer robust Brier delta (wins/n) | p |
|---|---|---|---|---|---|
| CAMELYON17 / PHIKON | Random | 0.0497 (8/10) | 0.009 | 0.0187 (7/10) | 0.074 |
| CAMELYON17 / PHIKON | Entropy | 0.0171 (6/10) | 0.384 | 0.0185 (7/10) | 0.191 |
| CAMELYON17 / PHIKON | Robust EER | 0.0214 (5/10) | 0.267 | 0.0176 (4/10) | 0.187 |
| CAMELYON17 / PHIKON | RIVA safe-cost | 0.0142 (6/10) | 0.508 | 0.0135 (6/10) | 0.417 |
| CAMELYON17 / PHIKON | RIVA-L (Laplace branch) | 0.0278 (7/10) | 0.145 | 0.0204 (7/10) | 0.229 |
| CAMELYON17 / PHIKON | RIVA-L + EB cert | 0.0278 (7/10) | 0.145 | 0.0204 (7/10) | 0.229 |
| CAMELYON17 / PHIKON | BADGE | 0.0083 (7/10) | 0.761 | 0.0137 (6/10) | 0.402 |
| CAMELYON17 / DINOv2 | Random | -0.0238 (3/10) | 0.110 | -0.0108 (4/10) | 0.137 |
| CAMELYON17 / DINOv2 | Entropy | -0.0820 (1/10) | 0.001 | -0.0415 (0/10) | 0.000 |
| CAMELYON17 / DINOv2 | Robust EER | -0.0013 (4/10) | 0.761 | -0.0015 (3/10) | 0.603 |
| CAMELYON17 / DINOv2 | RIVA safe-cost | 0.0058 (6/10) | 0.404 | 0.0047 (7/10) | 0.315 |
| CAMELYON17 / DINOv2 | RIVA-L (Laplace branch) | -0.0057 (6/10) | 0.673 | -0.0044 (4/10) | 0.607 |
| CAMELYON17 / DINOv2 | RIVA-L + EB cert | -0.0057 (6/10) | 0.673 | -0.0044 (4/10) | 0.607 |
| CAMELYON17 / DINOv2 | BADGE | -0.0824 (1/10) | 0.002 | -0.0421 (1/10) | 0.001 |
| MHIST / PHIKON | Random | -0.0325 (3/10) | 0.065 | -0.0260 (3/10) | 0.021 |
| MHIST / PHIKON | Entropy | -0.0132 (4/10) | 0.093 | 0.0110 (6/10) | 0.265 |
| MHIST / PHIKON | Robust EER | 0.0000 (0/10) | NA | 0.0000 (0/10) | NA |
| MHIST / PHIKON | RIVA safe-cost | -0.0166 (2/10) | 0.006 | -0.0037 (5/10) | 0.479 |
| MHIST / PHIKON | RIVA-L (Laplace branch) | -0.0071 (2/10) | 0.087 | -0.0049 (3/10) | 0.126 |
| MHIST / PHIKON | RIVA-L + EB cert | -0.0071 (2/10) | 0.087 | -0.0049 (3/10) | 0.126 |
| MHIST / PHIKON | EPIG | -0.0340 (1/10) | 0.012 | -0.0132 (3/10) | 0.091 |
| MHIST / DINOv2 | Random | -0.0313 (1/10) | 0.115 | -0.0128 (2/10) | 0.262 |
| MHIST / DINOv2 | Entropy | -0.0185 (4/10) | 0.361 | -0.0004 (6/10) | 0.965 |
| MHIST / DINOv2 | Robust EER | 0.0000 (0/10) | NA | 0.0000 (0/10) | NA |
| MHIST / DINOv2 | RIVA safe-cost | -0.0001 (4/10) | 0.977 | -0.0064 (3/10) | 0.125 |
| MHIST / DINOv2 | RIVA-L (Laplace branch) | -0.0237 (1/10) | 0.063 | -0.0158 (3/10) | 0.041 |
| MHIST / DINOv2 | RIVA-L + EB cert | -0.0237 (1/10) | 0.063 | -0.0158 (3/10) | 0.041 |
| MHIST / DINOv2 | BADGE | -0.0502 (3/10) | 0.023 | -0.0165 (2/10) | 0.110 |
| PCam / DINOv2 | Random | -0.0307 (1/10) | 0.002 | -0.0171 (1/10) | 0.008 |
| PCam / DINOv2 | Entropy | -0.0628 (0/10) | 0.000 | -0.0307 (0/10) | 0.000 |
| PCam / DINOv2 | Robust EER | 0.0000 (0/10) | NA | 0.0000 (0/10) | NA |
| PCam / DINOv2 | RIVA safe-cost | 0.0079 (7/10) | 0.329 | 0.0064 (7/10) | 0.259 |
| PCam / DINOv2 | RIVA-L (Laplace branch) | -0.0543 (0/10) | 0.000 | -0.0298 (0/10) | 0.000 |
| PCam / DINOv2 | RIVA-L + EB cert | -0.0543 (0/10) | 0.000 | -0.0298 (0/10) | 0.000 |
| PCam / PHIKON | Random | -0.0215 (4/10) | 0.197 | -0.0207 (2/10) | 0.075 |
| PCam / PHIKON | Entropy | -0.0336 (3/10) | 0.090 | -0.0162 (3/10) | 0.196 |
| PCam / PHIKON | Robust EER | 0.0000 (0/10) | NA | 0.0000 (0/10) | NA |
| PCam / PHIKON | RIVA safe-cost | -0.0072 (4/10) | 0.135 | -0.0059 (4/10) | 0.093 |
| PCam / PHIKON | RIVA-L (Laplace branch) | -0.0228 (3/10) | 0.055 | -0.0183 (3/10) | 0.051 |
| PCam / PHIKON | RIVA-L + EB cert | -0.0228 (3/10) | 0.055 | -0.0183 (3/10) | 0.051 |
| PCam / PHIKON | BAIT (V-optimal) | -0.0350 (3/10) | 0.057 | -0.0285 (1/10) | 0.032 |
| CIFAR-10N / DINOv2 | Random | -0.0367 (0/10) | 0.009 | -0.0277 (0/10) | 0.000 |
| CIFAR-10N / DINOv2 | Entropy | -0.0545 (0/10) | 0.001 | -0.0419 (0/10) | 0.000 |
| CIFAR-10N / DINOv2 | Robust EER | 0.0000 (0/10) | NA | 0.0000 (0/10) | NA |
| CIFAR-10N / PHIKON | Random | -0.0169 (1/10) | 0.032 | -0.0269 (0/10) | 0.002 |
| CIFAR-10N / PHIKON | Entropy | -0.0230 (2/10) | 0.048 | 0.0034 (7/10) | 0.687 |
| CIFAR-10N / PHIKON | Robust EER | 0.0000 (0/10) | NA | 0.0000 (0/10) | NA |
| CIFAR-10N / PHIKON | Coreset | -0.0374 (1/10) | 0.005 | -0.0379 (0/10) | 0.000 |
| CAMELYON17 (expanded) / DINOv2 | Random | -0.0410 (2/10) | 0.047 | -0.0216 (2/10) | 0.058 |
| CAMELYON17 (expanded) / DINOv2 | Entropy | -0.0966 (0/10) | 0.000 | -0.0503 (0/10) | 0.000 |
| CAMELYON17 (expanded) / DINOv2 | Robust EER | 0.0041 (2/10) | 0.474 | 0.0037 (3/10) | 0.355 |
| CAMELYON17 (expanded) / DINOv2 | RIVA safe-cost | -0.0066 (4/10) | 0.262 | -0.0061 (4/10) | 0.062 |
| CAMELYON17 (expanded) / DINOv2 | RIVA-L (Laplace branch) | -0.0317 (1/10) | 0.012 | -0.0179 (3/10) | 0.017 |
| CAMELYON17 (expanded) / DINOv2 | RIVA-L + EB cert | -0.0317 (1/10) | 0.012 | -0.0179 (3/10) | 0.017 |
| PCam (expanded) / DINOv2 | Random | -0.0500 (0/10) | 0.001 | -0.0295 (0/10) | 0.003 |
| PCam (expanded) / DINOv2 | Entropy | -0.0665 (0/10) | 0.000 | -0.0341 (0/10) | 0.000 |
| PCam (expanded) / DINOv2 | Robust EER | 0.0000 (0/10) | NA | 0.0000 (0/10) | NA |
| PCam (expanded) / DINOv2 | RIVA safe-cost | -0.0035 (4/10) | 0.581 | -0.0014 (5/10) | 0.757 |
| PCam (expanded) / DINOv2 | RIVA-L (Laplace branch) | -0.0469 (0/10) | 0.000 | -0.0262 (0/10) | 0.001 |
| PCam (expanded) / DINOv2 | RIVA-L + EB cert | -0.0469 (0/10) | 0.000 | -0.0262 (0/10) | 0.001 |
| PCam (expanded) / DINOv2 | BAIT (V-optimal) | -0.0697 (0/10) | 0.000 | -0.0356 (1/10) | 0.002 |

All baselines and metrics: `paper/tables/riva_paired_contrasts.csv`.

## Deep-learning results

### DL-MLP head

| Setting | Seeds | RIVA AULC | Best non-RIVA baseline | Best AULC | RIVA - best | RIVA rank |
|---|---|---|---|---|---|---|
| CAMELYON17 / PHIKON | 10 | 0.5500 | BALD (Laplace) | 0.5790 | -0.0291 | 3/19 |
| CAMELYON17 / DINOv2 | 10 | 0.6334 | Entropy | 0.7168 | -0.0834 | 16/19 |
| MHIST / PHIKON | 10 | 0.5087 | Random | 0.5509 | -0.0421 | 17/19 |
| MHIST / DINOv2 | 10 | 0.6349 | BADGE | 0.6756 | -0.0407 | 15/19 |
| PCam / DINOv2 | 10 | 0.6843 | Entropy | 0.7523 | -0.0679 | 17/20 |
| PCam / PHIKON | 10 | 0.6535 | BALD (Laplace) | 0.7009 | -0.0473 | 17/19 |
| CIFAR-10N / DINOv2 | 10 | 0.8841 | Entropy | 0.9601 | -0.0759 | 10/12 |
| CIFAR-10N / PHIKON | 10 | 0.5621 | Entropy | 0.6034 | -0.0413 | 10/12 |
| CAMELYON17 (expanded) / DINOv2 | 10 | 0.5956 | Entropy | 0.7032 | -0.1076 | 18/19 |
| PCam (expanded) / DINOv2 | 10 | 0.6790 | BALD (Laplace) | 0.7573 | -0.0783 | 17/19 |

Full per-method table: `paper/tables/riva_dl_mlp_aulc.csv`.

### DL-CNN end-to-end ResNet-18

| Dataset | Seeds | RIVA AULC | Best non-RIVA baseline | Best AULC | RIVA - best | RIVA rank |
|---|---|---|---|---|---|---|
| CAMELYON17 | 3 | 0.5388 | Entropy | 0.6439 | -0.1051 | 3/5 |
| MHIST | 3 | 0.5297 | Robust EER | 0.5297 | 0.0000 | 1/5 |
| PCam | 3 | 0.5320 | Entropy | 0.6305 | -0.0985 | 4/5 |
| CIFAR-10N | 3 | 0.6205 | Entropy | 0.8117 | -0.1912 | 4/5 |

Full per-method table: `paper/tables/riva_dl_cnn_aulc.csv`. Figure: `paper/figures/riva_gap_to_best_baseline.png`.

## Certificate diagnostics

Across 245 setting/method diagnostics, `certified_steps` totalled 0 and `fallback_steps` totalled 55052. Look-ahead branch bounds were never certified; fallback was used for every RIVA look-ahead step.

| Setting | Certified steps | Fallback steps | Declared bounds | Eps per budget | Clusters | Mean negative Hessian fraction |
|---|---|---|---|---|---|---|
| CAMELYON17 / PHIKON | 0 | 3890 | 555120 | 2.0564, 1.6791, 1.6791 | 2, 3, 3 | 0.0000 |
| CAMELYON17 / DINOv2 | 0 | 4922 | 555120 | 2.0564, 1.6791, 1.6791 | 2, 3, 3 | 0.0000 |
| MHIST / PHIKON | 0 | 2414 | 82240 | 0.1313 | 435 | 0.0000 |
| MHIST / DINOv2 | 0 | 2412 | 82240 | 0.1313 | 435 | 0.0000 |
| PCam / DINOv2 | 0 | 1450 | 82240 | 0.0707 | 1500 | 0.0000 |
| PCam / PHIKON | 0 | 1450 | 82240 | 0.0707 | 1500 | 0.0000 |
| CIFAR-10N / DINOv2 | 0 | 1988 | 82240 | 0.1225 | 500 | 0.0000 |
| CIFAR-10N / PHIKON | 0 | 1990 | 82240 | 0.1225 | 500 | 0.0000 |
| CAMELYON17 (expanded) / DINOv2 | 0 | 4960 | 555120 | 2.0564, 1.6791, 1.6791 | 2, 3, 3 | 0.0000 |
| PCam (expanded) / DINOv2 | 0 | 1450 | 82240 | 0.0500 | 3000 | 0.0000 |

Full diagnostics table: `paper/tables/riva_certificate_diagnostics.csv`.

## Extended estimates

- Per-domain outer AULC and final-budget metrics for every domain, method and seed aggregate: `paper/tables/riva_per_domain_aulc.csv` (`.md`, `.tex`).
- Replay action/audit diagnostics (unique items, repeats, reference audits, cost per unique item): `paper/tables/riva_action_diagnostics.csv`.
- Paired 95% t-confidence intervals for RIVA, each baseline and the favourable paired difference: `paper/tables/riva_uncertainty_ci.csv`.
- Extended evidence export: `docs/evidence/riva_pathology_extended_2026_12_29.json`.

Mean replay diagnostics across acquisition settings: RIVA repeat rate 0.6840 vs Robust EER 0.6896 and Random 0.0244; reference-audit share 0.2946 vs 0.2914 and 0.4377; cost per unique item 6.1810 vs 6.1944 and 1.9225.

Paired 95% CI positive-favourable counts (acquisition): Outer worst BAcc vs Robust EER: 0/10 settings (mean delta 0.0024); Outer worst BAcc vs Random: 1/10 settings (mean delta -0.0235); Outer robust Brier vs Robust EER: 0/10 settings (mean delta 0.0020); Outer robust Brier vs Random: 0/10 settings (mean delta -0.0174).

## Findings

- RIVA does not show general predictive superiority over the baselines on the measured grids. On the acquisition surface it ranks first (including ties) in 1 of 10 settings (CAMELYON17 / PHIKON) with mean rank 19.60/32; its paired deltas versus the best baseline are shown above.
- With DL-MLP heads RIVA ranks first (including ties) in 0 of 10 settings (none) with mean rank 14.00/32; with end-to-end DL-CNN it ranks first in 1 of 4 datasets (MHIST) with mean rank 3.00/5.
- Expanded dataset coverage: CAMELYON17 (expanded) (18200 items: 9000 pool/2400 dev/6800 outer); PCam (expanded) (16000 items: 10000 pool/3000 dev/3000 outer). Expanded acquisition settings contribute 2 of 10 acquisition/DL-MLP settings; DL-CNN remains on the 4 base datasets.
- The simultaneous lower-confidence-bound certificate certified 0 switch steps across 245 diagnostics; look-ahead branches were never certified and RIVA fallback was invoked for every RIVA look-ahead step.
- These are development-protocol measurements with limited seed counts (10 acquisition, 10 DL-MLP, 3 CNN), fixed annotation channels, and outer domains equal to development domains for 4 of 6 datasets. They are not confirmatory evidence of superiority.

## Reproduction

```bash
.venv/bin/python scripts/prepare_riva_expanded.py
.venv/bin/python scripts/run_riva_pathology.py summarize
.venv/bin/python scripts/export_riva_pathology_results.py
```
