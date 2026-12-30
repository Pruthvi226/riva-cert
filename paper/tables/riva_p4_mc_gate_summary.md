| Gate | Requirement | Status | Details |
| --- | --- | --- | --- |
| gate1_per_setting | all 4 baseline classes beaten (CI low > 0, Holm p < 0.05) | {'midog25_r5': False, 'midog25_r10': False, 'camelyon17_r5': False, 'camelyon17_r10': False, 'mhist_r5': False, 'mhist_r7': False} | 0/6 settings pass |
| gate2_real_noise_and_domain_shift | >=2 primary datasets incl. MHIST and CAMELYON17/MIDOG | False | passed datasets=[] |
| gate3_cost_ratio_robustness | mean delta >= 0 vs all 4 class reps at both ratios of counted datasets | False | {"camelyon17": {"settings": ["camelyon17_r5", "camelyon17_r10"], "both_ratios_positive_all_reps": false, "per_setting_positive_all_reps": {"camelyon17_r5": false, "camelyon17_r10": true}}, "mhist": {"settings": ["mhist_r5", "mhist_r7"], "both_ratios_positive_all_reps": false, "per_setting_positive_all_reps": {"mhist_r5": false, "mhist_r7": false}}, "midog25": {"settings": ["midog25_r5", "midog25_r10"], "both_ratios_positive_all_reps": false, "per_setting_positive_all_reps": {"midog25_r5": false, "midog25_r10": false}}} |
| gate4_source_degradation_diagnostic | no significant dev-source loss (diagnostic) | False | {"midog25_r5": false, "midog25_r10": false, "camelyon17_r5": true, "camelyon17_r10": true, "mhist_r5": true, "mhist_r7": true} |
| overall_superiority_declared | all gates hold (gate4 diagnostic) | False |  |
