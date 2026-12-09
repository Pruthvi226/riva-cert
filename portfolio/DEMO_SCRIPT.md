# Demonstrate the verified OfficeHome workbench

Use the reproduced Art fold head from `runs/reproduction_2026_12_09/officehome/low/art_42.json` and its matching feature cache and development roles. If this is a fresh session, restore private Kaggle version 1 and recreate the restricted OfficeHome label table from the authorized release. The workbench expects its conventional workspace layout. [Artifact recovery](../docs/ARTIFACT_RECOVERY.md) · [Workbench setup](../README.md) · [Verified workspace layout](../docs/RESUME.md)

1. Start the workbench on loopback using a fresh SQLite database. Open the dataset dashboard and identify the three development domains and the trained ResNet-50 head. The source run used 94 simulated training units.
2. Select entropy and allow one additional unit. Run one round and show the permitted replay label, ledger entry and recomputed Brier scores. Download the JSON report.
3. Start a new random-policy replay with one additional unit from the same source head. Run one round and inspect the domain scores in both reports.
4. Explain why the published comparison charges labels used for scoring. Show the existing OfficeHome figure and then report the CAMELYON17 patient counts and the limitations of simulated costs.

This demonstration covers the verified local clean-channel workflow. Availability of a real human annotation workspace, repeat-channel acquisition and the new pairing method remains open. [OfficeHome figure](../paper/figures/officehome_cost_matching.pdf) · [Development findings](../docs/EXPERIMENTAL_FINDINGS.md)
