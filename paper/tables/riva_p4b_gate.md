| Gate | Dataset | Setting | Comparison | Baseline | Delta | Boot CI low | Boot CI high | Boot p | Holm p | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gate1 | camelyon17 | camelyon17_r3 | cheap_only | bait_cheap | 0.1385 | 0.1205 | 0.1462 | 0.0005 | 0.0020 | True |
| gate1 | camelyon17 | camelyon17_r3 | expert_only | entropy_expert | 0.0452 | 0.0360 | 0.0559 | 0.0005 | 0.0020 | True |
| gate1 | camelyon17 | camelyon17_r3 | routed | entropy_routed_nc | 0.0522 | 0.0431 | 0.0634 | 0.0005 | 0.0020 | True |
| gate1 | camelyon17 | camelyon17_r3 | active_lab | active_lab_nc | 0.1345 | 0.1164 | 0.1400 | 0.0005 | 0.0020 | True |
| gate4_dev_diagnostic | camelyon17 | camelyon17_r3 | cheap_only | bait_cheap | 0.1808 | 0.0938 | 0.1652 | 0.0005 |  | True |
| gate4_dev_diagnostic | camelyon17 | camelyon17_r3 | expert_only | entropy_expert | 0.0886 | 0.0089 | 0.0746 | 0.0110 |  | True |
| gate4_dev_diagnostic | camelyon17 | camelyon17_r3 | routed | entropy_routed_nc | 0.0920 | 0.0128 | 0.0784 | 0.0070 |  | True |
| gate4_dev_diagnostic | camelyon17 | camelyon17_r3 | active_lab | active_lab_nc | 0.1581 | 0.0613 | 0.1404 | 0.0005 |  | True |
| gate1 | camelyon17 | camelyon17_r4 | cheap_only | bait_cheap | 0.1304 | 0.1137 | 0.1397 | 0.0005 | 0.0020 | True |
| gate1 | camelyon17 | camelyon17_r4 | expert_only | entropy_expert | 0.0578 | 0.0482 | 0.0673 | 0.0005 | 0.0020 | True |
| gate1 | camelyon17 | camelyon17_r4 | routed | entropy_routed_nc | 0.0655 | 0.0563 | 0.0770 | 0.0005 | 0.0020 | True |
| gate1 | camelyon17 | camelyon17_r4 | active_lab | active_lab_nc | 0.1264 | 0.1103 | 0.1325 | 0.0005 | 0.0020 | True |
| gate4_dev_diagnostic | camelyon17 | camelyon17_r4 | cheap_only | bait_cheap | 0.1822 | 0.0907 | 0.1650 | 0.0005 |  | True |
| gate4_dev_diagnostic | camelyon17 | camelyon17_r4 | expert_only | entropy_expert | 0.1019 | 0.0166 | 0.0844 | 0.0060 |  | True |
| gate4_dev_diagnostic | camelyon17 | camelyon17_r4 | routed | entropy_routed_nc | 0.1071 | 0.0214 | 0.0923 | 0.0040 |  | True |
| gate4_dev_diagnostic | camelyon17 | camelyon17_r4 | active_lab | active_lab_nc | 0.1595 | 0.0599 | 0.1385 | 0.0005 |  | True |
| gate1 | nucls | nucls_r3 | cheap_only | random_cheap | -0.0774 | -0.1124 | -0.0801 | 0.0005 | 0.0020 | False |
| gate1 | nucls | nucls_r3 | expert_only | random_expert | -0.0774 | -0.1124 | -0.0801 | 0.0005 | 0.0020 | False |
| gate1 | nucls | nucls_r3 | routed | entropy_routed | -0.0774 | -0.1124 | -0.0801 | 0.0005 | 0.0020 | False |
| gate1 | nucls | nucls_r3 | active_lab | active_lab | -0.0774 | -0.1124 | -0.0801 | 0.0005 | 0.0020 | False |
| gate4_dev_diagnostic | nucls | nucls_r3 | cheap_only | random_cheap | -0.0553 | -0.0722 | -0.0460 | 0.0005 |  | False |
| gate4_dev_diagnostic | nucls | nucls_r3 | expert_only | random_expert | -0.0552 | -0.0720 | -0.0457 | 0.0005 |  | False |
| gate4_dev_diagnostic | nucls | nucls_r3 | routed | entropy_routed | -0.0553 | -0.0722 | -0.0460 | 0.0005 |  | False |
| gate4_dev_diagnostic | nucls | nucls_r3 | active_lab | active_lab | -0.0553 | -0.0722 | -0.0460 | 0.0005 |  | False |
| gate1 | nucls | nucls_r5 | cheap_only | random_cheap | -0.0731 | -0.1097 | -0.0759 | 0.0005 | 0.0020 | False |
| gate1 | nucls | nucls_r5 | expert_only | random_expert | -0.0731 | -0.1097 | -0.0759 | 0.0005 | 0.0020 | False |
| gate1 | nucls | nucls_r5 | routed | entropy_routed | -0.0731 | -0.1097 | -0.0759 | 0.0005 | 0.0020 | False |
| gate1 | nucls | nucls_r5 | active_lab | active_lab | -0.0731 | -0.1097 | -0.0759 | 0.0005 | 0.0020 | False |
| gate4_dev_diagnostic | nucls | nucls_r5 | cheap_only | random_cheap | -0.0547 | -0.0730 | -0.0421 | 0.0005 |  | False |
| gate4_dev_diagnostic | nucls | nucls_r5 | expert_only | random_expert | -0.0547 | -0.0729 | -0.0421 | 0.0005 |  | False |
| gate4_dev_diagnostic | nucls | nucls_r5 | routed | entropy_routed | -0.0547 | -0.0730 | -0.0421 | 0.0005 |  | False |
| gate4_dev_diagnostic | nucls | nucls_r5 | active_lab | active_lab | -0.0547 | -0.0730 | -0.0421 | 0.0005 |  | False |
