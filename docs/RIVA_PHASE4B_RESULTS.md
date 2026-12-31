# Phase 4B results: asymmetric multi-channel RIVA (RIVA-BR-CAL-v2)

Measured from the locked 25-seed sweep. Config: `configs/riva_pathology_phase4b.json` (sha256 `59a45640b7f71126...`). Loaded 3600 result cells (8 settings x 25 seeds x 18 methods) from `runs/riva_pathology_phase4b/results/`.

## Verdict

- Gate 1 (beats all baseline classes): **True** (per setting: {"camelyon17_r3": true, "camelyon17_r4": true, "nucls_r3": false, "nucls_r5": false, "mhist_r3": false, "mhist_r5": false, "cg_r3": false, "cg_r5": false})
- Gate 2 (dual-dataset consistency): **False** (datasets passing Gate 1: ['camelyon17'])
- Gate 3 (active multi-channel verification): **True**
- Gate 4 (cost-ratio & source stability): **False**
- **Overall superiority declared: False**

Pre-sweep development sanity gate (protocol §6, dev splits, seeds 0–4, measured before the outer sweep): CAMELYON17 passes; CrowdGleason FAILS (dev AULC 0.5334 vs `riva_br_cheap` 0.5883; minority-class expert rate 0.174 vs 0.423 availability), so CrowdGleason is an explicit negative and cannot satisfy Gate 2 regardless of its outer sweep results.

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
| mhist | mhist_r3 | active_lab_nc | 1 | 0.5606 | 0.0508 | 0.000 |
| mhist | mhist_r3 | riva_br_cal_v2 | 2 | 0.5514 | 0.0529 | 0.224 |
| mhist | mhist_r3 | random_expert | 3 | 0.5451 | 0.0407 | 0.949 |
| mhist | mhist_r3 | riva_br_cal | 4 | 0.5372 | 0.0393 | 0.032 |
| mhist | mhist_r3 | riva_br_cheap | 5 | 0.5369 | 0.0432 | 0.000 |
| mhist | mhist_r3 | bait_expert | 6 | 0.5348 | 0.0426 | 0.949 |
| mhist | mhist_r3 | entropy_routed_nc | 7 | 0.5331 | 0.0405 | 0.941 |
| mhist | mhist_r3 | riva | 8 | 0.5328 | 0.0479 | 0.296 |
| mhist | mhist_r3 | random_cheap | 9 | 0.5318 | 0.0238 | 0.000 |
| mhist | mhist_r3 | riva_lap | 10 | 0.5310 | 0.0446 | 0.369 |
| mhist | mhist_r3 | entropy_expert | 11 | 0.5245 | 0.0351 | 0.949 |
| mhist | mhist_r3 | badge_expert | 12 | 0.5226 | 0.0350 | 0.949 |
| mhist | mhist_r3 | badge_cheap | 13 | 0.5220 | 0.0295 | 0.000 |
| mhist | mhist_r3 | entropy_routed | 14 | 0.5203 | 0.0161 | 0.000 |
| mhist | mhist_r3 | entropy_cheap | 15 | 0.5179 | 0.0196 | 0.000 |
| mhist | mhist_r3 | active_lab | 16 | 0.5178 | 0.0196 | 0.000 |
| mhist | mhist_r3 | bait_cheap | 17 | 0.5175 | 0.0156 | 0.000 |
| mhist | mhist_r3 | bait_channel | 18 | 0.5175 | 0.0156 | 0.000 |
| mhist | mhist_r5 | active_lab_nc | 1 | 0.5602 | 0.0506 | 0.000 |
| mhist | mhist_r5 | riva_br_cal_v2 | 2 | 0.5488 | 0.0438 | 0.148 |
| mhist | mhist_r5 | riva_br_cal | 3 | 0.5393 | 0.0446 | 0.014 |
| mhist | mhist_r5 | riva_br_cheap | 4 | 0.5375 | 0.0429 | 0.000 |
| mhist | mhist_r5 | random_expert | 5 | 0.5357 | 0.0434 | 0.949 |
| mhist | mhist_r5 | bait_expert | 6 | 0.5349 | 0.0507 | 0.949 |
| mhist | mhist_r5 | random_cheap | 7 | 0.5319 | 0.0230 | 0.000 |
| mhist | mhist_r5 | riva_lap | 8 | 0.5316 | 0.0497 | 0.474 |
| mhist | mhist_r5 | entropy_routed_nc | 9 | 0.5297 | 0.0383 | 0.917 |
| mhist | mhist_r5 | riva | 10 | 0.5292 | 0.0509 | 0.410 |
| mhist | mhist_r5 | entropy_expert | 11 | 0.5255 | 0.0412 | 0.949 |
| mhist | mhist_r5 | entropy_routed | 12 | 0.5230 | 0.0203 | 0.000 |
| mhist | mhist_r5 | badge_cheap | 13 | 0.5219 | 0.0295 | 0.000 |
| mhist | mhist_r5 | badge_expert | 14 | 0.5195 | 0.0358 | 0.949 |
| mhist | mhist_r5 | entropy_cheap | 15 | 0.5179 | 0.0196 | 0.000 |
| mhist | mhist_r5 | active_lab | 16 | 0.5179 | 0.0196 | 0.000 |
| mhist | mhist_r5 | bait_cheap | 17 | 0.5175 | 0.0152 | 0.000 |
| mhist | mhist_r5 | bait_channel | 18 | 0.5175 | 0.0152 | 0.000 |
| crowdgleason | cg_r3 | riva_br_cheap | 1 | 0.5012 | 0.0143 | 0.000 |
| crowdgleason | cg_r3 | active_lab_nc | 2 | 0.4977 | 0.0153 | 0.000 |
| crowdgleason | cg_r3 | riva_br_cal | 3 | 0.4964 | 0.0173 | 0.083 |
| crowdgleason | cg_r3 | badge_cheap | 4 | 0.4953 | 0.0251 | 0.000 |
| crowdgleason | cg_r3 | riva_lap | 5 | 0.4906 | 0.0245 | 0.741 |
| crowdgleason | cg_r3 | entropy_expert | 6 | 0.4889 | 0.0306 | 0.965 |
| crowdgleason | cg_r3 | riva | 7 | 0.4883 | 0.0349 | 0.743 |
| crowdgleason | cg_r3 | badge_expert | 8 | 0.4882 | 0.0257 | 0.965 |
| crowdgleason | cg_r3 | bait_channel | 9 | 0.4866 | 0.0221 | 0.003 |
| crowdgleason | cg_r3 | entropy_cheap | 10 | 0.4860 | 0.0313 | 0.000 |
| crowdgleason | cg_r3 | active_lab | 11 | 0.4860 | 0.0313 | 0.000 |
| crowdgleason | cg_r3 | bait_cheap | 12 | 0.4854 | 0.0228 | 0.000 |
| crowdgleason | cg_r3 | entropy_routed_nc | 13 | 0.4847 | 0.0295 | 0.963 |
| crowdgleason | cg_r3 | random_cheap | 14 | 0.4841 | 0.0292 | 0.000 |
| crowdgleason | cg_r3 | random_expert | 15 | 0.4755 | 0.0259 | 0.965 |
| crowdgleason | cg_r3 | entropy_routed | 16 | 0.4745 | 0.0368 | 0.000 |
| crowdgleason | cg_r3 | riva_br_cal_v2 | 17 | 0.4693 | 0.0249 | 0.341 |
| crowdgleason | cg_r3 | bait_expert | 18 | 0.4661 | 0.0344 | 0.965 |
| crowdgleason | cg_r5 | riva_br_cheap | 1 | 0.5038 | 0.0123 | 0.000 |
| crowdgleason | cg_r5 | riva_br_cal | 2 | 0.4998 | 0.0159 | 0.026 |
| crowdgleason | cg_r5 | active_lab_nc | 3 | 0.4987 | 0.0157 | 0.000 |
| crowdgleason | cg_r5 | badge_cheap | 4 | 0.4949 | 0.0242 | 0.000 |
| crowdgleason | cg_r5 | entropy_routed_nc | 5 | 0.4929 | 0.0280 | 0.951 |
| crowdgleason | cg_r5 | entropy_expert | 6 | 0.4897 | 0.0286 | 0.966 |
| crowdgleason | cg_r5 | riva_lap | 7 | 0.4890 | 0.0294 | 0.820 |
| crowdgleason | cg_r5 | badge_expert | 8 | 0.4884 | 0.0277 | 0.966 |
| crowdgleason | cg_r5 | riva | 9 | 0.4880 | 0.0339 | 0.827 |
| crowdgleason | cg_r5 | bait_cheap | 10 | 0.4858 | 0.0232 | 0.000 |
| crowdgleason | cg_r5 | bait_channel | 11 | 0.4858 | 0.0232 | 0.000 |
| crowdgleason | cg_r5 | entropy_cheap | 12 | 0.4855 | 0.0314 | 0.000 |
| crowdgleason | cg_r5 | active_lab | 13 | 0.4855 | 0.0314 | 0.000 |
| crowdgleason | cg_r5 | random_cheap | 14 | 0.4842 | 0.0292 | 0.000 |
| crowdgleason | cg_r5 | random_expert | 15 | 0.4793 | 0.0287 | 0.966 |
| crowdgleason | cg_r5 | riva_br_cal_v2 | 16 | 0.4767 | 0.0257 | 0.258 |
| crowdgleason | cg_r5 | entropy_routed | 17 | 0.4696 | 0.0304 | 0.000 |
| crowdgleason | cg_r5 | bait_expert | 18 | 0.4675 | 0.0368 | 0.966 |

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
| mhist_r3 | cheap_only | random_cheap | 0.0196 | [0.0146, 0.0243] | 0.0005 | 0.002 | True |
| mhist_r3 | expert_only | random_expert | 0.0063 | [0.0014, 0.0117] | 0.016 | 0.016 | True |
| mhist_r3 | routed | entropy_routed_nc | 0.0183 | [0.0135, 0.0234] | 0.0005 | 0.002 | True |
| mhist_r3 | active_lab | active_lab_nc | -0.0092 | [-0.0142, -0.0044] | 0.0005 | 0.002 | False |
| mhist_r5 | cheap_only | random_cheap | 0.0168 | [0.0124, 0.0217] | 0.0005 | 0.002 | True |
| mhist_r5 | expert_only | random_expert | 0.0131 | [0.0081, 0.0183] | 0.0005 | 0.002 | True |
| mhist_r5 | routed | entropy_routed_nc | 0.0191 | [0.0147, 0.0237] | 0.0005 | 0.002 | True |
| mhist_r5 | active_lab | active_lab_nc | -0.0114 | [-0.0159, -0.0066] | 0.0005 | 0.002 | False |
| cg_r3 | cheap_only | badge_cheap | -0.0260 | [-0.0353, -0.0179] | 0.0005 | 0.002 | False |
| cg_r3 | expert_only | entropy_expert | -0.0196 | [-0.0295, -0.0135] | 0.0005 | 0.002 | False |
| cg_r3 | routed | entropy_routed_nc | -0.0154 | [-0.0260, -0.0072] | 0.0005 | 0.002 | False |
| cg_r3 | active_lab | active_lab_nc | -0.0285 | [-0.0378, -0.0217] | 0.0005 | 0.002 | False |
| cg_r5 | cheap_only | badge_cheap | -0.0183 | [-0.0266, -0.0098] | 0.0005 | 0.002 | False |
| cg_r5 | expert_only | entropy_expert | -0.0130 | [-0.0226, -0.0061] | 0.0005 | 0.002 | False |
| cg_r5 | routed | entropy_routed_nc | -0.0162 | [-0.0253, -0.0098] | 0.0005 | 0.002 | False |
| cg_r5 | active_lab | active_lab_nc | -0.0220 | [-0.0304, -0.0162] | 0.0005 | 0.002 | False |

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
| mhist | all | 3152 | 990 | n/a | n/a | n/a | n/a |
| mhist | role 0 | 1740 | 504 | n/a | n/a | n/a | n/a |
| mhist | role 1 | 435 | 126 | n/a | n/a | n/a | n/a |
| mhist | role 2 | 977 | 360 | n/a | n/a | n/a | n/a |
| crowdgleason | all | 21079 | 8582 | n/a | n/a | n/a | n/a |
| crowdgleason | role 0 | 13824 | 5850 | n/a | n/a | n/a | n/a |
| crowdgleason | role 1 | 2327 | 998 | n/a | n/a | n/a | n/a |
| crowdgleason | role 2 | 4928 | 1734 | n/a | n/a | n/a | n/a |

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
| mhist_r3 | riva_br_cal_v2 | 0.776 | 0.224 | 21.9 | 0.399 | 1.000 | 0.822 |
| mhist_r3 | riva_br_cal | 0.968 | 0.032 | 3.1 | 0.097 | 1.000 | 0.809 |
| mhist_r3 | riva_br_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.813 |
| mhist_r3 | entropy_routed | 1.000 | 0.000 | 0.0 | nan | nan | 0.804 |
| mhist_r3 | entropy_routed_nc | 0.059 | 0.941 | 92.2 | 0.376 | 1.000 | 0.829 |
| mhist_r3 | active_lab | 1.000 | 0.000 | 0.0 | nan | nan | 0.810 |
| mhist_r3 | bait_channel | 1.000 | 0.000 | 0.0 | 1.000 | 1.000 | 0.797 |
| mhist_r3 | entropy_expert | 0.051 | 0.949 | 93.0 | 0.366 | 1.000 | 0.827 |
| mhist_r3 | entropy_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.810 |
| mhist_r5 | riva_br_cal_v2 | 0.852 | 0.148 | 8.8 | 0.418 | 1.000 | 0.819 |
| mhist_r5 | riva_br_cal | 0.986 | 0.014 | 0.8 | 0.171 | 1.000 | 0.814 |
| mhist_r5 | riva_br_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.813 |
| mhist_r5 | entropy_routed | 1.000 | 0.000 | 0.0 | nan | nan | 0.811 |
| mhist_r5 | entropy_routed_nc | 0.083 | 0.917 | 54.1 | 0.350 | 1.000 | 0.819 |
| mhist_r5 | active_lab | 1.000 | 0.000 | 0.0 | nan | nan | 0.810 |
| mhist_r5 | bait_channel | 1.000 | 0.000 | 0.0 | nan | nan | 0.797 |
| mhist_r5 | entropy_expert | 0.051 | 0.949 | 56.0 | 0.345 | 1.000 | 0.827 |
| mhist_r5 | entropy_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.810 |
| cg_r3 | riva_br_cal_v2 | 0.659 | 0.341 | 48.7 | 0.428 | 0.000 | 0.907 |
| cg_r3 | riva_br_cal | 0.917 | 0.083 | 11.8 | 0.516 | 0.000 | 0.910 |
| cg_r3 | riva_br_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.910 |
| cg_r3 | entropy_routed | 1.000 | 0.000 | 0.0 | nan | nan | 0.899 |
| cg_r3 | entropy_routed_nc | 0.037 | 0.963 | 137.7 | 0.452 | 0.000 | 0.902 |
| cg_r3 | active_lab | 1.000 | 0.000 | 0.0 | nan | nan | 0.892 |
| cg_r3 | bait_channel | 0.997 | 0.003 | 0.5 | 0.889 | 0.000 | 0.899 |
| cg_r3 | entropy_expert | 0.035 | 0.965 | 138.0 | 0.448 | 0.000 | 0.896 |
| cg_r3 | entropy_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.892 |
| cg_r5 | riva_br_cal_v2 | 0.742 | 0.258 | 22.9 | 0.445 | 0.000 | 0.900 |
| cg_r5 | riva_br_cal | 0.974 | 0.026 | 2.3 | 0.401 | 0.000 | 0.908 |
| cg_r5 | riva_br_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.910 |
| cg_r5 | entropy_routed | 1.000 | 0.000 | 0.0 | nan | nan | 0.899 |
| cg_r5 | entropy_routed_nc | 0.049 | 0.951 | 84.7 | 0.426 | 0.000 | 0.907 |
| cg_r5 | active_lab | 1.000 | 0.000 | 0.0 | nan | nan | 0.891 |
| cg_r5 | bait_channel | 1.000 | 0.000 | 0.0 | nan | nan | 0.900 |
| cg_r5 | entropy_expert | 0.034 | 0.966 | 86.0 | 0.440 | 0.000 | 0.896 |
| cg_r5 | entropy_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.891 |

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
| mhist_r3 | cheap_only | random_cheap | 0.0320 | [0.0244, 0.0395] | False |
| mhist_r3 | expert_only | random_expert | 0.0222 | [0.0142, 0.0299] | False |
| mhist_r3 | routed | entropy_routed_nc | 0.0273 | [0.0197, 0.0350] | False |
| mhist_r3 | active_lab | active_lab_nc | 0.0069 | [-0.0009, 0.0145] | False |
| mhist_r5 | cheap_only | random_cheap | 0.0308 | [0.0231, 0.0384] | False |
| mhist_r5 | expert_only | random_expert | 0.0286 | [0.0204, 0.0364] | False |
| mhist_r5 | routed | entropy_routed_nc | 0.0270 | [0.0191, 0.0344] | False |
| mhist_r5 | active_lab | active_lab_nc | 0.0070 | [-0.0000, 0.0143] | False |
| cg_r3 | cheap_only | badge_cheap | -0.0232 | [-0.0310, -0.0140] | True |
| cg_r3 | expert_only | entropy_expert | -0.0220 | [-0.0299, -0.0123] | True |
| cg_r3 | routed | entropy_routed_nc | -0.0046 | [-0.0122, 0.0047] | False |
| cg_r3 | active_lab | active_lab_nc | -0.0346 | [-0.0419, -0.0251] | True |
| cg_r5 | cheap_only | badge_cheap | -0.0265 | [-0.0345, -0.0173] | True |
| cg_r5 | expert_only | entropy_expert | -0.0192 | [-0.0277, -0.0097] | True |
| cg_r5 | routed | entropy_routed_nc | -0.0104 | [-0.0177, -0.0018] | True |
| cg_r5 | active_lab | active_lab_nc | -0.0371 | [-0.0451, -0.0274] | True |

## Deliverables and limitations

- Protocol: `docs/RIVA_PHASE4B_PROTOCOL.md` (locked before the sweep)
- Config: `configs/riva_pathology_phase4b.json`
- Evidence: `/vercel/sandbox/repo/docs/evidence/riva_phase4b.json`
- Tables: `paper/tables/riva_p4b_*.{csv,md,tex}`
- Figures: `paper/figures/riva_p4b_*.{png,pdf}`
- Peak memory was not instrumented (`not_measured`); wall-clock times are not a controlled timing comparison.
- CAMELYON17 cheap noise is synthetic conditional; CrowdGleason uses real trainee-vs-expert votes (pool truth = trainee majority, outer truth = expert consensus); NuCLS uses real non-pathologist vs pathologist votes (truth = majority of held-out panels, uncommon-class positives rare -> underpowered, reported-only).
- MIDOG 2025 is excluded (near-0.50 BA linear-head headroom; see protocol section 3.5).

![AULC](../paper/figures/riva_p4b_aulc.png)
![Gap to best baseline](../paper/figures/riva_p4b_gap_to_best.png)
![Budget curves](../paper/figures/riva_p4b_budget_curves.png)
![Channel allocation](../paper/figures/riva_p4b_channel_allocation.png)
