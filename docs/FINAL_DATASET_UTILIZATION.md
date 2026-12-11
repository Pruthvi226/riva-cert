# Final dataset utilization

| Development dataset | Used source and independent outcomes | Annotation channel |
|---|---|---|
| CAMELYON17-WILDS | 3,328 official training patches, 26 patients, 30 slides and three hospitals. Two outcome patients per hospital in each role assignment. | Official patch labels and seeded synthetic first and repeat responses. |
| OfficeHome | 15,588 archive images of which 9,046 are in the current pool and 979 in each scoring or outcome half, across three domains. Historical multiclass experiments have separate analyses. | Clean public labels in the present binary task. |
| CIFAR-10N | 8,000 cached training images, joined by index to the official 50,000-item training annotation file. Outcome roles of 2,000 and 1,200 independently indexed images. | Two recorded human response slots and original binary reference. Slot identifiers do not identify persistent annotators. |
| MIDOG 2025 | Pinned training CSV release and archived duplicate-ID exclusions. Outcome roles of 121 and 71 specimens across seven tumor groups. Classification is conditional on supplied candidate locations. | Two recorded expert responses and panel majority. Those responses and the reference can be dependent. |
| NuCLS | Earlier exploratory asset. The audited settings had one available patient per development site. | Recorded decentralized cell annotations under the original release rules. |

The final experiments preserve patient, specimen or image separation across acquisition, scoring and outcome roles. Counts and hashes by role are in the source evidence. Swapping development scoring and outcome roles reuses the acquisition pool. Incidental source identifiers are excluded from the new result files. The official outer evaluation remains locked. [Source evidence](evidence/final_release/final_development_summary.json) · [Dataset licenses](DATASET_LICENSES.md) · [Role audit](LEAKAGE_AUDIT.md)
