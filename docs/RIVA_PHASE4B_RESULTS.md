# Phase 4B results: asymmetric multi-channel RIVA (RIVA-BR-CAL-v2)

Measured from the locked 25-seed sweep. Config: `configs/riva_pathology_phase4b.json` (sha256 `eed3a1e8118b298b...`). Loaded 1800 result cells (4 settings x 25 seeds x 18 methods) from `runs/riva_pathology_phase4b/results/`.

## Verdict

- Gate 1 (beats all baseline classes): **False** (per setting: {"camelyon17_r3": true, "camelyon17_r4": true, "nucls_r3": false, "nucls_r5": false})
- Gate 2 (dual-dataset consistency): **False** (datasets passing Gate 1: ['camelyon17'])
- Gate 3 (active multi-channel verification): **False**
- Gate 4 (cost-ratio & source stability): **False**
- **Overall superiority declared: False**

## Outer worst-domain balanced-accuracy AULC (25-seed mean)

| Dataset | Setting | Method | Rank | AULC | SD | Expert share |
| --- | --- | --- | --- | --- | --- | --- |
| camelyon17 | camelyon17_r3 | riva_br_cal_v2 | 1 | 0.7451 | 0.0350 | 0.235 |
| camelyon17 | camelyon17_r3 | entropy_expert | 2 | 0.6998 | 0.0221 | 0.895 |
| camelyon17 | camelyon17_r3 | entropy_routed_nc | 3 | 0.6929 | 0.0312 | 0.893 |
| camelyon17 | camelyon17_r3 | badge_expert | 4 | 0.6910 | 0.0437 | 0.895 |
| camelyon17 | camelyon17_r3 | bait_expert | 5 | 0.6759 | 0.0283 | 0.895 |
| camelyon17 | camelyon17_r3 | riva_br_cheap | 6 | 0.6650 | 0.0360 | 0.000 |
| camelyon17 | camelyon17_r3 | riva_br_cal | 7 | 0.6448 | 0.0408 | 0.260 |
| camelyon17 | camelyon17_r3 | riva | 8 | 0.6381 | 0.0458 | 0.400 |
| camelyon17 | camelyon17_r3 | bait_channel | 9 | 0.6363 | 0.0365 | 0.638 |
| camelyon17 | camelyon17_r3 | riva_lap | 10 | 0.6296 | 0.0519 | 0.337 |
| camelyon17 | camelyon17_r3 | active_lab_nc | 11 | 0.6105 | 0.0692 | 0.000 |
| camelyon17 | camelyon17_r3 | random_expert | 12 | 0.6079 | 0.0375 | 0.895 |
| camelyon17 | camelyon17_r3 | bait_cheap | 13 | 0.6065 | 0.0538 | 0.000 |
| camelyon17 | camelyon17_r3 | badge_cheap | 14 | 0.6013 | 0.0609 | 0.000 |
| camelyon17 | camelyon17_r3 | entropy_cheap | 15 | 0.5945 | 0.0579 | 0.000 |
| camelyon17 | camelyon17_r3 | active_lab | 16 | 0.5945 | 0.0579 | 0.000 |
| camelyon17 | camelyon17_r3 | entropy_routed | 17 | 0.5897 | 0.0539 | 0.000 |
| camelyon17 | camelyon17_r3 | random_cheap | 18 | 0.5788 | 0.0443 | 0.000 |
| camelyon17 | camelyon17_r4 | riva_br_cal_v2 | 1 | 0.7369 | 0.0363 | 0.210 |
| camelyon17 | camelyon17_r4 | entropy_expert | 2 | 0.6792 | 0.0285 | 0.895 |
| camelyon17 | camelyon17_r4 | entropy_routed_nc | 3 | 0.6715 | 0.0346 | 0.877 |
| camelyon17 | camelyon17_r4 | badge_expert | 4 | 0.6703 | 0.0442 | 0.895 |
| camelyon17 | camelyon17_r4 | riva_br_cheap | 5 | 0.6650 | 0.0360 | 0.000 |
| camelyon17 | camelyon17_r4 | bait_expert | 6 | 0.6616 | 0.0309 | 0.895 |
| camelyon17 | camelyon17_r4 | riva_br_cal | 7 | 0.6514 | 0.0446 | 0.238 |
| camelyon17 | camelyon17_r4 | riva | 8 | 0.6295 | 0.0419 | 0.583 |
| camelyon17 | camelyon17_r4 | riva_lap | 9 | 0.6220 | 0.0534 | 0.393 |
| camelyon17 | camelyon17_r4 | bait_channel | 10 | 0.6189 | 0.0488 | 0.317 |
| camelyon17 | camelyon17_r4 | active_lab_nc | 11 | 0.6105 | 0.0692 | 0.000 |
| camelyon17 | camelyon17_r4 | bait_cheap | 12 | 0.6065 | 0.0538 | 0.000 |
| camelyon17 | camelyon17_r4 | badge_cheap | 13 | 0.6013 | 0.0609 | 0.000 |
| camelyon17 | camelyon17_r4 | entropy_cheap | 14 | 0.5945 | 0.0579 | 0.000 |
| camelyon17 | camelyon17_r4 | active_lab | 15 | 0.5945 | 0.0579 | 0.000 |
| camelyon17 | camelyon17_r4 | random_expert | 16 | 0.5938 | 0.0383 | 0.895 |
| camelyon17 | camelyon17_r4 | entropy_routed | 17 | 0.5888 | 0.0546 | 0.000 |
| camelyon17 | camelyon17_r4 | random_cheap | 18 | 0.5788 | 0.0443 | 0.000 |
| nucls | nucls_r3 | random_cheap | 1 | 0.5000 | 0.0000 | 0.000 |
| nucls | nucls_r3 | entropy_cheap | 2 | 0.5000 | 0.0000 | 0.000 |
| nucls | nucls_r3 | badge_cheap | 3 | 0.5000 | 0.0000 | 0.000 |
| nucls | nucls_r3 | bait_cheap | 4 | 0.5000 | 0.0000 | 0.000 |
| nucls | nucls_r3 | random_expert | 5 | 0.5000 | 0.0000 | 0.833 |
| nucls | nucls_r3 | entropy_expert | 6 | 0.5000 | 0.0000 | 0.833 |
| nucls | nucls_r3 | badge_expert | 7 | 0.5000 | 0.0000 | 0.833 |
| nucls | nucls_r3 | bait_expert | 8 | 0.5000 | 0.0000 | 0.833 |
| nucls | nucls_r3 | entropy_routed | 9 | 0.5000 | 0.0000 | 0.333 |
| nucls | nucls_r3 | active_lab | 10 | 0.5000 | 0.0000 | 0.458 |
| nucls | nucls_r3 | bait_channel | 11 | 0.5000 | 0.0000 | 0.103 |
| nucls | nucls_r3 | riva | 12 | 0.5000 | 0.0000 | 0.833 |
| nucls | nucls_r3 | riva_lap | 13 | 0.5000 | 0.0000 | 0.742 |
| nucls | nucls_r3 | riva_br_cheap | 14 | 0.5000 | 0.0000 | 0.000 |
| nucls | nucls_r3 | riva_br_cal | 15 | 0.5000 | 0.0000 | 0.305 |
| nucls | nucls_r3 | entropy_routed_nc | 16 | 0.4995 | 0.0018 | 0.833 |
| nucls | nucls_r3 | active_lab_nc | 17 | 0.4990 | 0.0012 | 0.421 |
| nucls | nucls_r3 | riva_br_cal_v2 | 18 | 0.4226 | 0.0324 | 0.216 |
| nucls | nucls_r5 | random_cheap | 1 | 0.5000 | 0.0000 | 0.000 |
| nucls | nucls_r5 | entropy_cheap | 2 | 0.5000 | 0.0000 | 0.000 |
| nucls | nucls_r5 | badge_cheap | 3 | 0.5000 | 0.0000 | 0.000 |
| nucls | nucls_r5 | bait_cheap | 4 | 0.5000 | 0.0000 | 0.000 |
| nucls | nucls_r5 | random_expert | 5 | 0.5000 | 0.0000 | 0.833 |
| nucls | nucls_r5 | entropy_expert | 6 | 0.5000 | 0.0000 | 0.833 |
| nucls | nucls_r5 | badge_expert | 7 | 0.5000 | 0.0000 | 0.833 |
| nucls | nucls_r5 | bait_expert | 8 | 0.5000 | 0.0000 | 0.833 |
| nucls | nucls_r5 | entropy_routed | 9 | 0.5000 | 0.0000 | 0.311 |
| nucls | nucls_r5 | entropy_routed_nc | 10 | 0.5000 | 0.0000 | 0.623 |
| nucls | nucls_r5 | active_lab | 11 | 0.5000 | 0.0000 | 0.374 |
| nucls | nucls_r5 | bait_channel | 12 | 0.5000 | 0.0000 | 0.062 |
| nucls | nucls_r5 | riva | 13 | 0.5000 | 0.0000 | 0.833 |
| nucls | nucls_r5 | riva_lap | 14 | 0.5000 | 0.0000 | 0.740 |
| nucls | nucls_r5 | riva_br_cheap | 15 | 0.5000 | 0.0000 | 0.000 |
| nucls | nucls_r5 | riva_br_cal | 16 | 0.5000 | 0.0000 | 0.228 |
| nucls | nucls_r5 | active_lab_nc | 17 | 0.4995 | 0.0010 | 0.324 |
| nucls | nucls_r5 | riva_br_cal_v2 | 18 | 0.4269 | 0.0348 | 0.264 |

## Paired contrasts vs baseline class representatives

| Setting | Class | Representative | Delta AULC | Bootstrap 95% CI | Boot p | Holm p | Gate1 pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| camelyon17_r3 | cheap_only | bait_cheap | 0.1385 | [0.1205, 0.1462] | 0.0005 | 0.002 | True |
| camelyon17_r3 | expert_only | entropy_expert | 0.0452 | [0.0360, 0.0559] | 0.0005 | 0.002 | True |
| camelyon17_r3 | routed | entropy_routed_nc | 0.0522 | [0.0431, 0.0634] | 0.0005 | 0.002 | True |
| camelyon17_r3 | active_lab | active_lab_nc | 0.1345 | [0.1164, 0.1400] | 0.0005 | 0.002 | True |
| camelyon17_r4 | cheap_only | bait_cheap | 0.1304 | [0.1137, 0.1397] | 0.0005 | 0.002 | True |
| camelyon17_r4 | expert_only | entropy_expert | 0.0578 | [0.0482, 0.0673] | 0.0005 | 0.002 | True |
| camelyon17_r4 | routed | entropy_routed_nc | 0.0655 | [0.0563, 0.0770] | 0.0005 | 0.002 | True |
| camelyon17_r4 | active_lab | active_lab_nc | 0.1264 | [0.1103, 0.1325] | 0.0005 | 0.002 | True |
| nucls_r3 | cheap_only | random_cheap | -0.0774 | [-0.1124, -0.0801] | 0.0005 | 0.002 | False |
| nucls_r3 | expert_only | random_expert | -0.0774 | [-0.1124, -0.0801] | 0.0005 | 0.002 | False |
| nucls_r3 | routed | entropy_routed | -0.0774 | [-0.1124, -0.0801] | 0.0005 | 0.002 | False |
| nucls_r3 | active_lab | active_lab | -0.0774 | [-0.1124, -0.0801] | 0.0005 | 0.002 | False |
| nucls_r5 | cheap_only | random_cheap | -0.0731 | [-0.1097, -0.0759] | 0.0005 | 0.002 | False |
| nucls_r5 | expert_only | random_expert | -0.0731 | [-0.1097, -0.0759] | 0.0005 | 0.002 | False |
| nucls_r5 | routed | entropy_routed | -0.0731 | [-0.1097, -0.0759] | 0.0005 | 0.002 | False |
| nucls_r5 | active_lab | active_lab | -0.0731 | [-0.1097, -0.0759] | 0.0005 | 0.002 | False |

## Data and channel prevalence (measured from prepared manifests)

| Dataset | Role | N | Label positives | Cheap positives | Expert positives | Cheap acc vs label | Expert acc vs label |
| --- | --- | --- | --- | --- | --- | --- | --- |
| camelyon17 | all | 9100 | 2376 | n/a | n/a | n/a | n/a |
| camelyon17 | role 0 | 4500 | 770 | n/a | n/a | n/a | n/a |
| camelyon17 | role 1 | 1200 | 509 | n/a | n/a | n/a | n/a |
| camelyon17 | role 2 | 3400 | 1097 | n/a | n/a | n/a | n/a |
| nucls | all | 914 | 35 | 3 | 150 | 0.965 | 0.822 |
| nucls | role 0 | 185 | 4 | 1 | 11 | 0.984 | 0.951 |
| nucls | role 1 | 257 | 4 | 1 | 43 | 0.988 | 0.825 |
| nucls | role 2 | 472 | 27 | 1 | 96 | 0.945 | 0.769 |

CAMELYON17 channels are synthetic conditional draws (noise matrices in the config), so observed channel labels are not stored in its manifest; NuCLS channels come from real non-pathologist (NP) and pathologist (JP.1-3) votes.

NuCLS used only the staged Evaluation table `datasets/nucls_multirater/eval_ptruth.csv` (plus 53 anchor images); the Unbiased-control table is not staged locally. Because the pool contains few label positives, most NuCLS methods collapse to a constant predictor (worst-domain BA = 0.5000); this is a real headroom limitation of the dataset at slide-grouped splits, not a missing run.

## Channel allocation

| Setting | Method | Cheap cost share | Expert cost share | Expert queries | Expert on minority | Expert on shifted | Cheap acc vs label |
| --- | --- | --- | --- | --- | --- | --- | --- |
| camelyon17_r3 | riva_br_cal_v2 | 0.765 | 0.235 | 33.6 | 0.402 | 0.301 | 0.756 |
| camelyon17_r3 | riva_br_cal | 0.740 | 0.260 | 37.2 | 0.319 | 0.407 | 0.702 |
| camelyon17_r3 | riva_br_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.713 |
| camelyon17_r3 | entropy_routed | 1.000 | 0.000 | 0.0 | nan | nan | 0.699 |
| camelyon17_r3 | entropy_routed_nc | 0.107 | 0.893 | 127.8 | 0.449 | 0.363 | 0.750 |
| camelyon17_r3 | active_lab | 1.000 | 0.000 | 0.0 | nan | nan | 0.671 |
| camelyon17_r3 | bait_channel | 0.362 | 0.638 | 91.2 | 0.379 | 0.419 | 0.732 |
| camelyon17_r3 | entropy_expert | 0.105 | 0.895 | 128.0 | 0.454 | 0.386 | 0.749 |
| camelyon17_r3 | entropy_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.671 |
| camelyon17_r4 | riva_br_cal_v2 | 0.790 | 0.210 | 22.5 | 0.412 | 0.302 | 0.746 |
| camelyon17_r4 | riva_br_cal | 0.762 | 0.238 | 25.5 | 0.298 | 0.477 | 0.711 |
| camelyon17_r4 | riva_br_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.713 |
| camelyon17_r4 | entropy_routed | 1.000 | 0.000 | 0.0 | nan | nan | 0.697 |
| camelyon17_r4 | entropy_routed_nc | 0.123 | 0.877 | 94.1 | 0.447 | 0.359 | 0.749 |
| camelyon17_r4 | active_lab | 1.000 | 0.000 | 0.0 | nan | nan | 0.671 |
| camelyon17_r4 | bait_channel | 0.683 | 0.317 | 34.0 | 0.306 | 0.536 | 0.713 |
| camelyon17_r4 | entropy_expert | 0.105 | 0.895 | 96.0 | 0.454 | 0.388 | 0.749 |
| camelyon17_r4 | entropy_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.671 |
| nucls_r3 | riva_br_cal_v2 | 0.784 | 0.216 | 13.0 | 0.088 | nan | 0.983 |
| nucls_r3 | riva_br_cal | 0.695 | 0.305 | 18.3 | 0.002 | nan | 0.982 |
| nucls_r3 | riva_br_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.983 |
| nucls_r3 | entropy_routed | 0.667 | 0.333 | 20.0 | 0.049 | nan | 0.983 |
| nucls_r3 | entropy_routed_nc | 0.167 | 0.833 | 50.0 | 0.019 | nan | 0.988 |
| nucls_r3 | active_lab | 0.542 | 0.458 | 27.5 | 0.043 | nan | 0.992 |
| nucls_r3 | bait_channel | 0.897 | 0.103 | 6.2 | 0.000 | nan | 0.985 |
| nucls_r3 | entropy_expert | 0.167 | 0.833 | 50.0 | 0.024 | nan | 0.988 |
| nucls_r3 | entropy_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.988 |
| nucls_r5 | riva_br_cal_v2 | 0.736 | 0.264 | 9.5 | 0.064 | nan | 0.983 |
| nucls_r5 | riva_br_cal | 0.772 | 0.228 | 8.2 | 0.000 | nan | 0.982 |
| nucls_r5 | riva_br_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.983 |
| nucls_r5 | entropy_routed | 0.689 | 0.311 | 11.2 | 0.062 | nan | 0.983 |
| nucls_r5 | entropy_routed_nc | 0.377 | 0.623 | 22.4 | 0.050 | nan | 0.988 |
| nucls_r5 | active_lab | 0.626 | 0.374 | 13.5 | 0.042 | nan | 0.985 |
| nucls_r5 | bait_channel | 0.938 | 0.062 | 2.2 | 0.000 | nan | 0.986 |
| nucls_r5 | entropy_expert | 0.167 | 0.833 | 30.0 | 0.016 | nan | 0.988 |
| nucls_r5 | entropy_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.988 |

## Source degradation diagnostic (dev inner domains)

| Setting | Class | Representative | Dev delta AULC | Dev bootstrap 95% CI | Significant loss |
| --- | --- | --- | --- | --- | --- |
| camelyon17_r3 | cheap_only | bait_cheap | 0.1808 | [0.0938, 0.1652] | False |
| camelyon17_r3 | expert_only | entropy_expert | 0.0886 | [0.0089, 0.0746] | False |
| camelyon17_r3 | routed | entropy_routed_nc | 0.0920 | [0.0128, 0.0784] | False |
| camelyon17_r3 | active_lab | active_lab_nc | 0.1581 | [0.0613, 0.1404] | False |
| camelyon17_r4 | cheap_only | bait_cheap | 0.1822 | [0.0907, 0.1650] | False |
| camelyon17_r4 | expert_only | entropy_expert | 0.1019 | [0.0166, 0.0844] | False |
| camelyon17_r4 | routed | entropy_routed_nc | 0.1071 | [0.0214, 0.0923] | False |
| camelyon17_r4 | active_lab | active_lab_nc | 0.1595 | [0.0599, 0.1385] | False |
| nucls_r3 | cheap_only | random_cheap | -0.0553 | [-0.0722, -0.0460] | True |
| nucls_r3 | expert_only | random_expert | -0.0552 | [-0.0720, -0.0457] | True |
| nucls_r3 | routed | entropy_routed | -0.0553 | [-0.0722, -0.0460] | True |
| nucls_r3 | active_lab | active_lab | -0.0553 | [-0.0722, -0.0460] | True |
| nucls_r5 | cheap_only | random_cheap | -0.0547 | [-0.0730, -0.0421] | True |
| nucls_r5 | expert_only | random_expert | -0.0547 | [-0.0729, -0.0421] | True |
| nucls_r5 | routed | entropy_routed | -0.0547 | [-0.0730, -0.0421] | True |
| nucls_r5 | active_lab | active_lab | -0.0547 | [-0.0730, -0.0421] | True |

## Deliverables and limitations

- Protocol: `docs/RIVA_PHASE4B_PROTOCOL.md` (locked before the sweep)
- Config: `configs/riva_pathology_phase4b.json`
- Evidence: `docs/evidence/riva_phase4b.json`
- Tables: `paper/tables/riva_p4b_*.{csv,md,tex}`
- Figures: `paper/figures/riva_p4b_*.{png,pdf}`
- Peak memory was not instrumented (`not_measured`); wall-clock times are not a controlled timing comparison.
- CAMELYON17 cheap noise is synthetic conditional; NuCLS uses real non-pathologist vs pathologist votes (truth = majority of held-out panels, 27 outer positives -> underpowered).
- MIDOG 2025 is excluded (near-0.50 BA linear-head headroom; see protocol section 4).

![AULC](../paper/figures/riva_p4b_aulc.png)
![Gap to best baseline](../paper/figures/riva_p4b_gap_to_best.png)
![Budget curves](../paper/figures/riva_p4b_budget_curves.png)
![Channel allocation](../paper/figures/riva_p4b_channel_allocation.png)
