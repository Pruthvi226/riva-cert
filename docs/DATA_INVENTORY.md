# Data inventory

| Dataset | Kaggle identifier | Mounted path | Metadata status |
|---|---|---|---|
| CAMELYON17-WILDS | Pending | Not mounted | No release schema, cluster counts or split hashes available |
| NuCLS single-rater | Pending | Not mounted | Reference provenance and group mapping pending |
| NuCLS multi-rater | Pending | Not mounted | Shared IDs, raw replayable votes, rater roles and coverage pending |
| External vision task | Pending selection | Not mounted | Version, split and license pending |

The depth-two directory listing returned only /kaggle/input. No data schema, benchmark version or exact mount path can be verified. The official CAMELYON17 patch evaluation and custom grouped LOHO answer different questions. Audit feasibility requires independent patient/slide counts per development domain after disjoint partitioning. NuCLS replay additionally requires matching individual votes and reference provenance.

[WILDS dataset documentation](https://wilds.stanford.edu/datasets/) · [NuCLS author repository](https://github.com/PathologyDataScience/NuCLS)
