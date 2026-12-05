# Confirmatory protocol draft

Status as of 5 December 2026 UTC. Development evidence only. Outer evaluation awaits protocol freeze and supervisor approval.

## Question and comparison

At equal total annotation expenditure, does the development-selected acquisition strategy produce a practically meaningful improvement in worst-domain predictive performance over the strongest established baseline selected from development results? The confirmatory test must include that baseline, random acquisition, and fixed scoring-budget robust EER. A cross-fitted policy can remain an ablation if it fails the development selection rule. Keep the final policy definition, any calibration action, fallback rules and scoring-label expenditures fixed during evaluation.

## Candidate design to complete before freeze

| Item | Draft specification |
|---|---|
| Primary estimand | Paired difference in normalized area under the common spend curve for worst-domain balanced accuracy across predeclared held-out domain folds, as defined in the controlling protocol. |
| Separate CAMELYON17 estimand | Official WILDS accuracy for the official test hospital. Report research LOHO Brier separately with patch loss averaged by patient and then hospital. |
| Secondary outcomes | Class coverage, hospital-level Brier, balanced accuracy, compute time and peak memory. Specify the outcome direction and whether it is patient-macro before freezing. |
| Expenditure | Charge initial, new training, repeat, calibration, scoring and audit purchases. Report compute separately. Simulated unit costs remain explicit. |
| Data and seeds | Freeze patient/slide-disjoint manifests and their digests. Declare training-only channels and any validation use. Use the protocol's planned seed counts subject to recorded feasibility. Repeated seeds measure policy variability. |
| Missingness and multiplicity | Report all missing runs and solver failures. Freeze retry, replacement and possible censoring rules before inspecting outcomes. Use Holm adjustment for the prespecified baseline comparisons. |
| Independent sampling | Use patient/slide grouping where supported. Report effects for each fixed hospital. Use cluster bootstrap only where group counts and assumptions support the estimand. |
| Target effect and compute cap | Open. Use development variability, baseline performance and study resources to set the minimum important effect and execution cap. |

Record the approved protocol revision, configuration and source hashes, frozen effect threshold, classifier and encoder revisions, seed list, split digests, cost grid and planned report commands. Prepare the analysis in development fixtures before requesting approval. [Controlling protocol](RESEARCH_PROTOCOL.md) · [Approval record](PROTOCOL_LOCK.md)
