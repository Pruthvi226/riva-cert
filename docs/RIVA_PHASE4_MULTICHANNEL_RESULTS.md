# RIVA Phase 4 Multi-Channel Results (Measured)

Loaded 1320 result cells (6 settings × 10 seeds × 22 methods) from `runs/riva_pathology_phase4_mc/results/`.
Locked config `configs/riva_pathology_phase4_multichannel.json` sha256 `30cdc0df30d262d2ced8e599bf2f8e30cebc1ed4d9e4454e49c0b755b2ba560d`; bootstrap B=2000, seed=20261228.

## Gate verdict

- Overall superiority declared: **False**
- Gate 1 per setting: `{'midog25_r5': False, 'midog25_r10': False, 'camelyon17_r5': False, 'camelyon17_r10': False, 'mhist_r5': False, 'mhist_r7': False}`
- Gate 2 (real-noise + domain-shift, >=2 primary datasets incl. MHIST and CAMELYON17/MIDOG): **False**; passed datasets: `[]`
- Gate 3 (cost-ratio robustness): **False**
- Gate 4 (source degradation, diagnostic on dev): **False**

Operationalization: Gate1 pass at a setting requires all four class comparisons (best cheap-only, best expert-only, entropy_routed, active_lab) to have cluster-bootstrap 95% CI lower > 0 and Holm-adjusted bootstrap p < 0.05. Gate2 requires Gate1 passes in at least two distinct primary datasets including MHIST and either CAMELYON17 or MIDOG 2025. Gate3 requires mean delta >= 0 versus all four class representatives at both cost ratios of every dataset counted in Gate2. Gate4 is diagnostic on dev inner domains (no independent held-out source split exists) and requires no significant loss (CI upper >= 0).

## Primary outer worst-domain balanced-accuracy AULC

| Setting | Method | Rank | AULC (mean ± SD) | Final worst BA | Final worst macro-F1 | Final worst ECE | Dev worst BA AULC (diag) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| midog25_r5 | entropy_cheap | 1 | 0.4981 ± 0.0027 | 0.4994 | 0.4282 | 0.1913 | 0.4955 |
| midog25_r5 | margin_cheap | 2 | 0.4981 ± 0.0027 | 0.4994 | 0.4282 | 0.1913 | 0.4955 |
| midog25_r5 | active_lab | 3 | 0.4981 ± 0.0027 | 0.4994 | 0.4282 | 0.1913 | 0.4955 |
| midog25_r5 | bait_cheap | 4 | 0.4976 ± 0.0040 | 0.4992 | 0.4289 | 0.0876 | 0.4911 |
| midog25_r5 | bait_channel | 5 | 0.4976 ± 0.0040 | 0.4992 | 0.4289 | 0.0876 | 0.4911 |
| midog25_r5 | entropy_routed | 6 | 0.4972 ± 0.0028 | 0.4991 | 0.4296 | 0.1920 | 0.4895 |
| midog25_r5 | badge_cheap | 7 | 0.4972 ± 0.0029 | 0.4996 | 0.4306 | 0.1773 | 0.4920 |
| midog25_r5 | entropy_expert | 8 | 0.4967 ± 0.0060 | 0.5000 | 0.4264 | 0.2041 | 0.4894 |
| midog25_r5 | margin_expert | 9 | 0.4967 ± 0.0060 | 0.5000 | 0.4264 | 0.2041 | 0.4894 |
| midog25_r5 | bald_cheap | 10 | 0.4965 ± 0.0059 | 0.4991 | 0.4345 | 0.0952 | 0.4904 |
| midog25_r5 | epig_cheap | 11 | 0.4956 ± 0.0040 | 0.4955 | 0.4358 | 0.1057 | 0.4824 |
| midog25_r5 | bait_expert | 12 | 0.4942 ± 0.0060 | 0.4969 | 0.4329 | 0.1694 | 0.4790 |
| midog25_r5 | badge_expert | 13 | 0.4934 ± 0.0083 | 0.5000 | 0.4301 | 0.1984 | 0.4878 |
| midog25_r5 | bald_expert | 14 | 0.4932 ± 0.0175 | 0.5046 | 0.4582 | 0.1578 | 0.4721 |
| midog25_r5 | random_cheap | 15 | 0.4897 ± 0.0110 | 0.4970 | 0.4378 | 0.1087 | 0.4824 |
| midog25_r5 | riva_br_cheap | 16 | 0.4853 ± 0.0212 | 0.4927 | 0.4407 | 0.1364 | 0.4842 |
| midog25_r5 | riva_br_mc | 17 | 0.4853 ± 0.0212 | 0.4927 | 0.4407 | 0.1364 | 0.4842 |
| midog25_r5 | riva_br_cal | 18 | 0.4853 ± 0.0212 | 0.4927 | 0.4407 | 0.1364 | 0.4842 |
| midog25_r5 | epig_expert | 19 | 0.4840 ± 0.0143 | 0.4836 | 0.4415 | 0.1672 | 0.4751 |
| midog25_r5 | random_expert | 20 | 0.4820 ± 0.0270 | 0.4932 | 0.4413 | 0.1677 | 0.4677 |
| midog25_r5 | riva_lap | 21 | 0.4801 ± 0.0209 | 0.4982 | 0.4388 | 0.1556 | 0.4689 |
| midog25_r5 | riva | 22 | 0.4733 ± 0.0185 | 0.4747 | 0.4467 | 0.1710 | 0.4590 |
| midog25_r10 | entropy_cheap | 1 | 0.4981 ± 0.0027 | 0.4994 | 0.4282 | 0.1913 | 0.4955 |
| midog25_r10 | margin_cheap | 2 | 0.4981 ± 0.0027 | 0.4994 | 0.4282 | 0.1913 | 0.4955 |
| midog25_r10 | active_lab | 3 | 0.4981 ± 0.0027 | 0.4994 | 0.4282 | 0.1913 | 0.4955 |
| midog25_r10 | bait_cheap | 4 | 0.4976 ± 0.0040 | 0.4992 | 0.4289 | 0.0876 | 0.4911 |
| midog25_r10 | bait_channel | 5 | 0.4976 ± 0.0040 | 0.4992 | 0.4289 | 0.0876 | 0.4911 |
| midog25_r10 | entropy_routed | 6 | 0.4976 ± 0.0024 | 0.4988 | 0.4304 | 0.1897 | 0.4926 |
| midog25_r10 | badge_cheap | 7 | 0.4972 ± 0.0029 | 0.4996 | 0.4306 | 0.1773 | 0.4920 |
| midog25_r10 | bald_cheap | 8 | 0.4965 ± 0.0059 | 0.4991 | 0.4345 | 0.0952 | 0.4904 |
| midog25_r10 | epig_cheap | 9 | 0.4956 ± 0.0040 | 0.4955 | 0.4358 | 0.1057 | 0.4824 |
| midog25_r10 | entropy_expert | 10 | 0.4941 ± 0.0116 | 0.4996 | 0.4263 | 0.1908 | 0.4797 |
| midog25_r10 | margin_expert | 11 | 0.4941 ± 0.0116 | 0.4996 | 0.4263 | 0.1908 | 0.4797 |
| midog25_r10 | bait_expert | 12 | 0.4922 ± 0.0119 | 0.4950 | 0.4473 | 0.1911 | 0.4707 |
| midog25_r10 | random_cheap | 13 | 0.4897 ± 0.0110 | 0.4970 | 0.4378 | 0.1087 | 0.4824 |
| midog25_r10 | bald_expert | 14 | 0.4893 ± 0.0219 | 0.4932 | 0.4674 | 0.2135 | 0.4594 |
| midog25_r10 | badge_expert | 15 | 0.4870 ± 0.0174 | 0.4984 | 0.4304 | 0.1933 | 0.4801 |
| midog25_r10 | riva_br_cheap | 16 | 0.4853 ± 0.0212 | 0.4927 | 0.4407 | 0.1364 | 0.4842 |
| midog25_r10 | riva_br_mc | 17 | 0.4853 ± 0.0212 | 0.4927 | 0.4407 | 0.1364 | 0.4842 |
| midog25_r10 | riva_br_cal | 18 | 0.4853 ± 0.0212 | 0.4927 | 0.4407 | 0.1364 | 0.4842 |
| midog25_r10 | epig_expert | 19 | 0.4830 ± 0.0228 | 0.4865 | 0.4468 | 0.1762 | 0.4663 |
| midog25_r10 | random_expert | 20 | 0.4777 ± 0.0350 | 0.4807 | 0.4500 | 0.1862 | 0.4615 |
| midog25_r10 | riva | 21 | 0.4761 ± 0.0209 | 0.4812 | 0.4459 | 0.2063 | 0.4554 |
| midog25_r10 | riva_lap | 22 | 0.4702 ± 0.0251 | 0.4650 | 0.4210 | 0.2217 | 0.4690 |
| camelyon17_r5 | riva_br_cheap | 1 | 0.6736 ± 0.0401 | 0.7109 | 0.7300 | 0.1428 | 0.7016 |
| camelyon17_r5 | entropy_expert | 2 | 0.6730 ± 0.0428 | 0.7273 | 0.7489 | 0.1334 | 0.6634 |
| camelyon17_r5 | margin_expert | 3 | 0.6730 ± 0.0428 | 0.7273 | 0.7489 | 0.1334 | 0.6634 |
| camelyon17_r5 | entropy_routed | 4 | 0.6720 ± 0.0363 | 0.7001 | 0.7172 | 0.1483 | 0.6325 |
| camelyon17_r5 | riva_br_cal | 5 | 0.6694 ± 0.0406 | 0.6968 | 0.7148 | 0.1519 | 0.7035 |
| camelyon17_r5 | bait_expert | 6 | 0.6689 ± 0.0235 | 0.7042 | 0.7242 | 0.1485 | 0.6888 |
| camelyon17_r5 | badge_expert | 7 | 0.6687 ± 0.0510 | 0.7301 | 0.7451 | 0.1235 | 0.6508 |
| camelyon17_r5 | riva_br_mc | 8 | 0.6683 ± 0.0399 | 0.6987 | 0.7165 | 0.1495 | 0.7087 |
| camelyon17_r5 | entropy_cheap | 9 | 0.6639 ± 0.0444 | 0.7130 | 0.7322 | 0.1356 | 0.6100 |
| camelyon17_r5 | margin_cheap | 10 | 0.6639 ± 0.0444 | 0.7130 | 0.7322 | 0.1356 | 0.6100 |
| camelyon17_r5 | active_lab | 11 | 0.6639 ± 0.0444 | 0.7130 | 0.7322 | 0.1356 | 0.6100 |
| camelyon17_r5 | bait_cheap | 12 | 0.6637 ± 0.0435 | 0.6995 | 0.7172 | 0.1506 | 0.6403 |
| camelyon17_r5 | bait_channel | 13 | 0.6633 ± 0.0425 | 0.6979 | 0.7153 | 0.1548 | 0.6421 |
| camelyon17_r5 | bald_cheap | 14 | 0.6587 ± 0.0418 | 0.7042 | 0.7212 | 0.1368 | 0.6191 |
| camelyon17_r5 | bald_expert | 15 | 0.6476 ± 0.0335 | 0.7040 | 0.7238 | 0.1435 | 0.6436 |
| camelyon17_r5 | badge_cheap | 16 | 0.6461 ± 0.0238 | 0.6930 | 0.7062 | 0.1339 | 0.6132 |
| camelyon17_r5 | riva_lap | 17 | 0.6337 ± 0.0512 | 0.6685 | 0.6765 | 0.1516 | 0.6781 |
| camelyon17_r5 | random_cheap | 18 | 0.6268 ± 0.0455 | 0.6446 | 0.6506 | 0.1506 | 0.6418 |
| camelyon17_r5 | epig_cheap | 19 | 0.6182 ± 0.0429 | 0.6495 | 0.6508 | 0.1362 | 0.6049 |
| camelyon17_r5 | random_expert | 20 | 0.6132 ± 0.0350 | 0.6329 | 0.6272 | 0.1823 | 0.6289 |
| camelyon17_r5 | riva | 21 | 0.6113 ± 0.0669 | 0.6311 | 0.6217 | 0.1667 | 0.6592 |
| camelyon17_r5 | epig_expert | 22 | 0.6031 ± 0.0249 | 0.6517 | 0.6587 | 0.1758 | 0.6218 |
| camelyon17_r10 | riva_br_cheap | 1 | 0.6736 ± 0.0401 | 0.7109 | 0.7300 | 0.1428 | 0.7016 |
| camelyon17_r10 | riva_br_mc | 2 | 0.6736 ± 0.0401 | 0.7109 | 0.7300 | 0.1428 | 0.7016 |
| camelyon17_r10 | riva_br_cal | 3 | 0.6736 ± 0.0401 | 0.7109 | 0.7300 | 0.1428 | 0.7016 |
| camelyon17_r10 | entropy_routed | 4 | 0.6701 ± 0.0369 | 0.7086 | 0.7285 | 0.1480 | 0.6258 |
| camelyon17_r10 | entropy_cheap | 5 | 0.6639 ± 0.0444 | 0.7130 | 0.7322 | 0.1356 | 0.6100 |
| camelyon17_r10 | margin_cheap | 6 | 0.6639 ± 0.0444 | 0.7130 | 0.7322 | 0.1356 | 0.6100 |
| camelyon17_r10 | active_lab | 7 | 0.6639 ± 0.0444 | 0.7130 | 0.7322 | 0.1356 | 0.6100 |
| camelyon17_r10 | bait_cheap | 8 | 0.6637 ± 0.0435 | 0.6995 | 0.7172 | 0.1506 | 0.6403 |
| camelyon17_r10 | bait_channel | 9 | 0.6637 ± 0.0435 | 0.6995 | 0.7172 | 0.1506 | 0.6403 |
| camelyon17_r10 | bald_cheap | 10 | 0.6587 ± 0.0418 | 0.7042 | 0.7212 | 0.1368 | 0.6191 |
| camelyon17_r10 | badge_cheap | 11 | 0.6461 ± 0.0238 | 0.6930 | 0.7062 | 0.1339 | 0.6132 |
| camelyon17_r10 | bait_expert | 12 | 0.6386 ± 0.0280 | 0.6963 | 0.7152 | 0.1392 | 0.6657 |
| camelyon17_r10 | badge_expert | 13 | 0.6344 ± 0.0402 | 0.6761 | 0.6885 | 0.1426 | 0.6328 |
| camelyon17_r10 | entropy_expert | 14 | 0.6337 ± 0.0439 | 0.6972 | 0.7099 | 0.1287 | 0.6457 |
| camelyon17_r10 | margin_expert | 15 | 0.6337 ± 0.0439 | 0.6972 | 0.7099 | 0.1287 | 0.6457 |
| camelyon17_r10 | random_cheap | 16 | 0.6268 ± 0.0455 | 0.6446 | 0.6506 | 0.1506 | 0.6418 |
| camelyon17_r10 | epig_cheap | 17 | 0.6182 ± 0.0429 | 0.6495 | 0.6508 | 0.1362 | 0.6049 |
| camelyon17_r10 | bald_expert | 18 | 0.6099 ± 0.0451 | 0.6664 | 0.6766 | 0.1456 | 0.6087 |
| camelyon17_r10 | riva | 19 | 0.6080 ± 0.0706 | 0.6196 | 0.5988 | 0.1553 | 0.6370 |
| camelyon17_r10 | riva_lap | 20 | 0.6064 ± 0.0554 | 0.6465 | 0.6464 | 0.1642 | 0.6393 |
| camelyon17_r10 | random_expert | 21 | 0.5959 ± 0.0307 | 0.6245 | 0.6204 | 0.1780 | 0.6116 |
| camelyon17_r10 | epig_expert | 22 | 0.5779 ± 0.0305 | 0.6020 | 0.5895 | 0.1981 | 0.6042 |
| mhist_r5 | random_cheap | 1 | 0.5293 ± 0.0186 | 0.5362 | 0.4958 | 0.1251 | 0.5205 |
| mhist_r5 | riva_br_mc | 2 | 0.5291 ± 0.0497 | 0.5442 | 0.5348 | 0.1373 | 0.5282 |
| mhist_r5 | riva_br_cal | 3 | 0.5291 ± 0.0497 | 0.5442 | 0.5348 | 0.1373 | 0.5282 |
| mhist_r5 | riva_br_cheap | 4 | 0.5260 ± 0.0469 | 0.5415 | 0.5289 | 0.1294 | 0.5270 |
| mhist_r5 | entropy_routed | 5 | 0.5179 ± 0.0203 | 0.5285 | 0.4659 | 0.1932 | 0.5131 |
| mhist_r5 | random_expert | 6 | 0.5172 ± 0.0178 | 0.5336 | 0.4981 | 0.1136 | 0.5082 |
| mhist_r5 | bait_cheap | 7 | 0.5163 ± 0.0100 | 0.5199 | 0.4448 | 0.2006 | 0.5103 |
| mhist_r5 | bait_channel | 8 | 0.5163 ± 0.0100 | 0.5199 | 0.4448 | 0.2006 | 0.5103 |
| mhist_r5 | epig_expert | 9 | 0.5162 ± 0.0367 | 0.5298 | 0.4871 | 0.1381 | 0.5084 |
| mhist_r5 | bait_expert | 10 | 0.5161 ± 0.0208 | 0.5344 | 0.4957 | 0.1661 | 0.5074 |
| mhist_r5 | entropy_cheap | 11 | 0.5145 ± 0.0126 | 0.5256 | 0.4560 | 0.2068 | 0.5085 |
| mhist_r5 | margin_cheap | 12 | 0.5145 ± 0.0126 | 0.5256 | 0.4560 | 0.2068 | 0.5085 |
| mhist_r5 | active_lab | 13 | 0.5145 ± 0.0126 | 0.5256 | 0.4560 | 0.2068 | 0.5085 |
| mhist_r5 | badge_cheap | 14 | 0.5127 ± 0.0160 | 0.5203 | 0.4576 | 0.2248 | 0.5110 |
| mhist_r5 | badge_expert | 15 | 0.5057 ± 0.0256 | 0.5121 | 0.4654 | 0.2583 | 0.4979 |
| mhist_r5 | entropy_expert | 16 | 0.5042 ± 0.0148 | 0.5095 | 0.4287 | 0.2360 | 0.4951 |
| mhist_r5 | margin_expert | 17 | 0.5042 ± 0.0148 | 0.5095 | 0.4287 | 0.2360 | 0.4951 |
| mhist_r5 | epig_cheap | 18 | 0.5030 ± 0.0286 | 0.5156 | 0.4597 | 0.1694 | 0.4945 |
| mhist_r5 | bald_cheap | 19 | 0.5028 ± 0.0100 | 0.5098 | 0.4229 | 0.2391 | 0.5030 |
| mhist_r5 | bald_expert | 20 | 0.5028 ± 0.0236 | 0.5135 | 0.4906 | 0.1884 | 0.5042 |
| mhist_r5 | riva_lap | 21 | 0.5008 ± 0.0315 | 0.5152 | 0.4924 | 0.1858 | 0.4985 |
| mhist_r5 | riva | 22 | 0.5002 ± 0.0271 | 0.4980 | 0.4665 | 0.1887 | 0.4904 |
| mhist_r7 | random_cheap | 1 | 0.5293 ± 0.0186 | 0.5362 | 0.4958 | 0.1251 | 0.5205 |
| mhist_r7 | riva_br_cheap | 2 | 0.5260 ± 0.0469 | 0.5415 | 0.5289 | 0.1294 | 0.5270 |
| mhist_r7 | riva_br_mc | 3 | 0.5225 ± 0.0468 | 0.5417 | 0.5295 | 0.1364 | 0.5252 |
| mhist_r7 | riva_br_cal | 4 | 0.5225 ± 0.0468 | 0.5417 | 0.5295 | 0.1364 | 0.5252 |
| mhist_r7 | entropy_routed | 5 | 0.5168 ± 0.0141 | 0.5281 | 0.4610 | 0.2097 | 0.5100 |
| mhist_r7 | bait_cheap | 6 | 0.5163 ± 0.0100 | 0.5199 | 0.4448 | 0.2006 | 0.5103 |
| mhist_r7 | bait_channel | 7 | 0.5163 ± 0.0100 | 0.5199 | 0.4448 | 0.2006 | 0.5103 |
| mhist_r7 | entropy_cheap | 8 | 0.5145 ± 0.0126 | 0.5256 | 0.4560 | 0.2068 | 0.5085 |
| mhist_r7 | margin_cheap | 9 | 0.5145 ± 0.0126 | 0.5256 | 0.4560 | 0.2068 | 0.5085 |
| mhist_r7 | active_lab | 10 | 0.5145 ± 0.0126 | 0.5256 | 0.4560 | 0.2068 | 0.5085 |
| mhist_r7 | bait_expert | 11 | 0.5143 ± 0.0252 | 0.5310 | 0.4856 | 0.1786 | 0.5065 |
| mhist_r7 | badge_cheap | 12 | 0.5127 ± 0.0160 | 0.5203 | 0.4576 | 0.2248 | 0.5110 |
| mhist_r7 | random_expert | 13 | 0.5122 ± 0.0212 | 0.5368 | 0.5064 | 0.1145 | 0.5030 |
| mhist_r7 | epig_expert | 14 | 0.5112 ± 0.0411 | 0.5209 | 0.4747 | 0.1557 | 0.5018 |
| mhist_r7 | riva | 15 | 0.5041 ± 0.0296 | 0.5212 | 0.4984 | 0.1476 | 0.4947 |
| mhist_r7 | badge_expert | 16 | 0.5041 ± 0.0229 | 0.5045 | 0.4605 | 0.2718 | 0.4956 |
| mhist_r7 | entropy_expert | 17 | 0.5031 ± 0.0154 | 0.5078 | 0.4321 | 0.2478 | 0.4923 |
| mhist_r7 | margin_expert | 18 | 0.5031 ± 0.0154 | 0.5078 | 0.4321 | 0.2478 | 0.4923 |
| mhist_r7 | epig_cheap | 19 | 0.5030 ± 0.0286 | 0.5156 | 0.4597 | 0.1694 | 0.4945 |
| mhist_r7 | bald_cheap | 20 | 0.5028 ± 0.0100 | 0.5098 | 0.4229 | 0.2391 | 0.5030 |
| mhist_r7 | riva_lap | 21 | 0.4999 ± 0.0341 | 0.5129 | 0.4944 | 0.1966 | 0.5011 |
| mhist_r7 | bald_expert | 22 | 0.4966 ± 0.0298 | 0.5026 | 0.4815 | 0.2033 | 0.4947 |

## Paired contrasts vs baseline class representatives

| Setting | Class | Representative | Delta AULC | Bootstrap 95% CI | Boot p | Holm p | Gate1 pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| midog25_r5 | cheap_only | entropy_cheap | -0.0128 | [-0.0205, -0.0090] | 0 | 0 | False |
| midog25_r5 | expert_only | entropy_expert | -0.0115 | [-0.0194, -0.0071] | 0 | 0 | False |
| midog25_r5 | routed | entropy_routed | -0.0120 | [-0.0194, -0.0075] | 0 | 0 | False |
| midog25_r5 | active_lab | active_lab | -0.0128 | [-0.0205, -0.0090] | 0 | 0 | False |
| midog25_r10 | cheap_only | entropy_cheap | -0.0128 | [-0.0205, -0.0090] | 0 | 0 | False |
| midog25_r10 | expert_only | entropy_expert | -0.0088 | [-0.0171, -0.0023] | 0.007 | 0.007 | False |
| midog25_r10 | routed | entropy_routed | -0.0123 | [-0.0197, -0.0079] | 0 | 0 | False |
| midog25_r10 | active_lab | active_lab | -0.0128 | [-0.0205, -0.0090] | 0 | 0 | False |
| camelyon17_r5 | cheap_only | entropy_cheap | 0.0055 | [-0.0100, 0.0189] | 0.512 | 1 | False |
| camelyon17_r5 | expert_only | entropy_expert | -0.0036 | [-0.0145, 0.0102] | 0.707 | 1 | False |
| camelyon17_r5 | routed | entropy_routed | -0.0026 | [-0.0167, 0.0089] | 0.569 | 1 | False |
| camelyon17_r5 | active_lab | active_lab | 0.0055 | [-0.0100, 0.0189] | 0.512 | 1 | False |
| camelyon17_r10 | cheap_only | entropy_cheap | 0.0097 | [-0.0065, 0.0238] | 0.258 | 0.774 | False |
| camelyon17_r10 | expert_only | bait_expert | 0.0350 | [0.0160, 0.0463] | 0 | 0 | True |
| camelyon17_r10 | routed | entropy_routed | 0.0035 | [-0.0131, 0.0163] | 0.727 | 0.774 | False |
| camelyon17_r10 | active_lab | active_lab | 0.0097 | [-0.0065, 0.0238] | 0.258 | 0.774 | False |
| mhist_r5 | cheap_only | random_cheap | -0.0002 | [-0.0070, 0.0070] | 0.952 | 0.952 | False |
| mhist_r5 | expert_only | random_expert | 0.0119 | [0.0048, 0.0196] | 0.001 | 0.002 | True |
| mhist_r5 | routed | entropy_routed | 0.0112 | [0.0044, 0.0182] | 0 | 0 | True |
| mhist_r5 | active_lab | active_lab | 0.0146 | [0.0079, 0.0214] | 0 | 0 | True |
| mhist_r7 | cheap_only | random_cheap | -0.0069 | [-0.0138, 0.0004] | 0.062 | 0.124 | False |
| mhist_r7 | expert_only | bait_expert | 0.0082 | [0.0009, 0.0154] | 0.028 | 0.088 | False |
| mhist_r7 | routed | entropy_routed | 0.0057 | [-0.0011, 0.0128] | 0.111 | 0.124 | False |
| mhist_r7 | active_lab | active_lab | 0.0080 | [0.0013, 0.0147] | 0.022 | 0.088 | False |

## Channel allocation and empirical cheap-label accuracy

| Setting | Method | Cheap cost share | Expert cost share | Expert queries | Expert on minority | Expert on shifted | Cheap accuracy vs label | Cal pairs | Cert/fallback |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| midog25_r5 | riva_br_cal | 1.000 | 0.000 | 0.0 | nan | nan | 0.954 | 0.0 | 0.0/0.0 |
| midog25_r5 | riva_br_mc | 1.000 | 0.000 | 0.0 | nan | nan | 0.954 | 0.0 | 0.0/0.0 |
| midog25_r5 | riva_br_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.954 | 0.0 | 0.0/0.0 |
| midog25_r5 | entropy_routed | 1.000 | 0.000 | 0.0 | nan | nan | 0.940 | 0.0 | 0.0/0.0 |
| midog25_r5 | active_lab | 1.000 | 0.000 | 0.0 | nan | nan | 0.936 | 0.0 | 0.0/0.0 |
| midog25_r5 | bait_channel | 1.000 | 0.000 | 0.0 | nan | nan | 0.957 | 0.0 | 0.0/0.0 |
| midog25_r5 | entropy_expert | 0.059 | 0.941 | 80.0 | 0.189 | 0.424 | 0.944 | 2.3 | 0.0/0.0 |
| midog25_r5 | entropy_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.936 | 0.0 | 0.0/0.0 |
| midog25_r10 | riva_br_cal | 1.000 | 0.000 | 0.0 | nan | nan | 0.954 | 0.0 | 0.0/0.0 |
| midog25_r10 | riva_br_mc | 1.000 | 0.000 | 0.0 | nan | nan | 0.954 | 0.0 | 0.0/0.0 |
| midog25_r10 | riva_br_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.954 | 0.0 | 0.0/0.0 |
| midog25_r10 | entropy_routed | 1.000 | 0.000 | 0.0 | nan | nan | 0.935 | 0.0 | 0.0/0.0 |
| midog25_r10 | active_lab | 1.000 | 0.000 | 0.0 | nan | nan | 0.936 | 0.0 | 0.0/0.0 |
| midog25_r10 | bait_channel | 1.000 | 0.000 | 0.0 | nan | nan | 0.957 | 0.0 | 0.0/0.0 |
| midog25_r10 | entropy_expert | 0.059 | 0.941 | 40.0 | 0.172 | 0.428 | 0.944 | 1.1 | 0.0/0.0 |
| midog25_r10 | entropy_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.936 | 0.0 | 0.0/0.0 |
| camelyon17_r5 | riva_br_cal | 0.985 | 0.015 | 1.3 | 0.469 | 0.188 | 0.843 | 0.7 | 0.0/0.0 |
| camelyon17_r5 | riva_br_mc | 0.988 | 0.012 | 1.1 | 0.625 | 0.125 | 0.838 | 0.7 | 0.0/0.0 |
| camelyon17_r5 | riva_br_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.843 | 0.0 | 0.0/0.0 |
| camelyon17_r5 | entropy_routed | 1.000 | 0.000 | 0.0 | nan | nan | 0.821 | 0.0 | 0.0/0.0 |
| camelyon17_r5 | active_lab | 1.000 | 0.000 | 0.0 | nan | nan | 0.796 | 0.0 | 0.0/0.0 |
| camelyon17_r5 | bait_channel | 0.980 | 0.020 | 1.8 | 0.333 | 0.400 | 0.827 | 1.8 | 0.0/0.0 |
| camelyon17_r5 | entropy_expert | 0.101 | 0.899 | 80.0 | 0.469 | 0.364 | 0.878 | 0.4 | 0.0/0.0 |
| camelyon17_r5 | entropy_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.796 | 0.0 | 0.0/0.0 |
| camelyon17_r10 | riva_br_cal | 1.000 | 0.000 | 0.0 | nan | nan | 0.843 | 0.0 | 0.0/0.0 |
| camelyon17_r10 | riva_br_mc | 1.000 | 0.000 | 0.0 | nan | nan | 0.843 | 0.0 | 0.0/0.0 |
| camelyon17_r10 | riva_br_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.843 | 0.0 | 0.0/0.0 |
| camelyon17_r10 | entropy_routed | 1.000 | 0.000 | 0.0 | nan | nan | 0.812 | 0.0 | 0.0/0.0 |
| camelyon17_r10 | active_lab | 1.000 | 0.000 | 0.0 | nan | nan | 0.796 | 0.0 | 0.0/0.0 |
| camelyon17_r10 | bait_channel | 1.000 | 0.000 | 0.0 | nan | nan | 0.825 | 0.0 | 0.0/0.0 |
| camelyon17_r10 | entropy_expert | 0.101 | 0.899 | 40.0 | 0.462 | 0.345 | 0.878 | 0.0 | 0.0/0.0 |
| camelyon17_r10 | entropy_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.796 | 0.0 | 0.0/0.0 |
| mhist_r5 | riva_br_cal | 0.976 | 0.024 | 1.4 | 0.048 | 1.000 | 0.812 | 0.0 | 0.0/0.0 |
| mhist_r5 | riva_br_mc | 0.976 | 0.024 | 1.4 | 0.048 | 1.000 | 0.812 | 0.0 | 0.0/0.0 |
| mhist_r5 | riva_br_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.808 | 0.0 | 0.0/0.0 |
| mhist_r5 | entropy_routed | 1.000 | 0.000 | 0.0 | nan | nan | 0.806 | 0.0 | 0.0/0.0 |
| mhist_r5 | active_lab | 1.000 | 0.000 | 0.0 | nan | nan | 0.812 | 0.0 | 0.0/0.0 |
| mhist_r5 | bait_channel | 1.000 | 0.000 | 0.0 | nan | nan | 0.792 | 0.0 | 0.0/0.0 |
| mhist_r5 | entropy_expert | 0.051 | 0.949 | 56.0 | 0.345 | 1.000 | 0.847 | 1.9 | 0.0/0.0 |
| mhist_r5 | entropy_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.812 | 0.0 | 0.0/0.0 |
| mhist_r7 | riva_br_cal | 0.983 | 0.017 | 0.7 | 0.133 | 1.000 | 0.809 | 0.0 | 0.0/0.0 |
| mhist_r7 | riva_br_mc | 0.983 | 0.017 | 0.7 | 0.133 | 1.000 | 0.809 | 0.0 | 0.0/0.0 |
| mhist_r7 | riva_br_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.808 | 0.0 | 0.0/0.0 |
| mhist_r7 | entropy_routed | 1.000 | 0.000 | 0.0 | nan | nan | 0.817 | 0.0 | 0.0/0.0 |
| mhist_r7 | active_lab | 1.000 | 0.000 | 0.0 | nan | nan | 0.812 | 0.0 | 0.0/0.0 |
| mhist_r7 | bait_channel | 1.000 | 0.000 | 0.0 | nan | nan | 0.792 | 0.0 | 0.0/0.0 |
| mhist_r7 | entropy_expert | 0.051 | 0.949 | 40.0 | 0.338 | 1.000 | 0.847 | 1.6 | 0.0/0.0 |
| mhist_r7 | entropy_cheap | 1.000 | 0.000 | 0.0 | nan | nan | 0.812 | 0.0 | 0.0/0.0 |

## Source degradation diagnostic (dev inner domains)

| Setting | Class | Representative | Dev delta AULC | Dev bootstrap 95% CI | Significant loss |
| --- | --- | --- | --- | --- | --- |
| midog25_r5 | cheap_only | entropy_cheap | -0.0114 | [-0.0239, -0.0113] | True |
| midog25_r5 | expert_only | entropy_expert | -0.0052 | [-0.0191, -0.0033] | True |
| midog25_r5 | routed | entropy_routed | -0.0053 | [-0.0186, -0.0032] | True |
| midog25_r5 | active_lab | active_lab | -0.0114 | [-0.0239, -0.0113] | True |
| midog25_r10 | cheap_only | entropy_cheap | -0.0114 | [-0.0239, -0.0113] | True |
| midog25_r10 | expert_only | entropy_expert | 0.0044 | [-0.0106, 0.0130] | False |
| midog25_r10 | routed | entropy_routed | -0.0085 | [-0.0209, -0.0069] | True |
| midog25_r10 | active_lab | active_lab | -0.0114 | [-0.0239, -0.0113] | True |
| camelyon17_r5 | cheap_only | entropy_cheap | 0.0935 | [0.0217, 0.0952] | False |
| camelyon17_r5 | expert_only | entropy_expert | 0.0401 | [-0.0063, 0.0619] | False |
| camelyon17_r5 | routed | entropy_routed | 0.0710 | [0.0100, 0.0755] | False |
| camelyon17_r5 | active_lab | active_lab | 0.0935 | [0.0217, 0.0952] | False |
| camelyon17_r10 | cheap_only | entropy_cheap | 0.0916 | [0.0223, 0.0942] | False |
| camelyon17_r10 | expert_only | bait_expert | 0.0359 | [-0.0008, 0.0740] | False |
| camelyon17_r10 | routed | entropy_routed | 0.0758 | [0.0152, 0.0856] | False |
| camelyon17_r10 | active_lab | active_lab | 0.0916 | [0.0223, 0.0942] | False |
| mhist_r5 | cheap_only | random_cheap | 0.0077 | [-0.0025, 0.0176] | False |
| mhist_r5 | expert_only | random_expert | 0.0199 | [0.0093, 0.0307] | False |
| mhist_r5 | routed | entropy_routed | 0.0150 | [0.0050, 0.0250] | False |
| mhist_r5 | active_lab | active_lab | 0.0197 | [0.0102, 0.0297] | False |
| mhist_r7 | cheap_only | random_cheap | 0.0047 | [-0.0053, 0.0149] | False |
| mhist_r7 | expert_only | bait_expert | 0.0186 | [0.0079, 0.0299] | False |
| mhist_r7 | routed | entropy_routed | 0.0151 | [0.0054, 0.0250] | False |
| mhist_r7 | active_lab | active_lab | 0.0167 | [0.0074, 0.0264] | False |

## Deliverables and limitations

- Protocol: `docs/RIVA_PHASE4_MULTICHANNEL_PROTOCOL.md`
- Evidence: `docs/evidence/riva_phase4_multichannel.json`
- Tables: `paper/tables/riva_p4_mc_*.{csv,md,tex}`
- Figures: `paper/figures/riva_p4_mc_*.{png,pdf}`
- Peak memory was not instrumented (`not_measured`); runtime is `wall_seconds` recorded under shared-host CPU contention and is not a controlled timing comparison.
- NuCLS unavailable; MHIST is the sole real multi-rater dataset. MHIST and MIDOG labels derive from the same recorded rater panel as the cheap channel (panel-overlap limitation); CAMELYON17 cheap noise is synthetic conditional with clean evaluation labels.
- No independent held-out source split exists; Gate 4 is diagnostic on dev inner-domain metrics.

## Limitations

- NuCLS unavailable (Dropbox content host blocked); MHIST is the sole real multi-rater dataset.
- MHIST and MIDOG 2025 evaluation labels derive from the same recorded rater panel as the cheap channel (panel-overlap limitation; no claim of strict rater independence).
- CAMELYON17 cheap noise is synthetic conditional (class/domain-dependent), evaluation labels are clean dataset labels.
- MIDOG shifted domain is domain 4 (single human inner domain); CAMELYON17 shifted domain is center 3.
- No independent held-out source split exists; Gate 4 is diagnostic on dev inner-domain metrics.
- Peak memory was not instrumented (reported as not_measured).
- wall_seconds was recorded under shared-host CPU contention during the sweep and is not a controlled timing comparison.

![AULC](../paper/figures/riva_p4_mc_aulc.png)
![Gap to best baseline](../paper/figures/riva_p4_mc_gap_to_best.png)
![Budget curves](../paper/figures/riva_p4_mc_budget_curves.png)
![Channel allocation](../paper/figures/riva_p4_mc_channel_allocation.png)
