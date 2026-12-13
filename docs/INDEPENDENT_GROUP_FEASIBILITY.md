# Independent development groups

The admitted CAMELYON17 split contains 14 pool patients, six scoring patients and six outcome patients across three hospitals. The outcome role has two patients per hospital. A metadata-only inspection read the hospital, patient and slide columns in four SHA-256-verified training shards. The 86,412 rows represented 15 distinct patients and yielded zero unassigned patients. No image or label column was read during this inventory. The official WILDS study reports 30 training slides across its three source hospitals, so the whole training archive could add at most four patients beyond the 26 already represented. That is an upper bound even if the remaining slides are from different patients. The official in-domain validation, OOD validation and test partitions remain closed. [WILDS study, Appendix B.4](https://proceedings.mlr.press/v139/koh21a.html) · [Official split code](https://github.com/p-lambda/wilds/blob/main/wilds/datasets/camelyon17_dataset.py)

MIDOG's corrected public v3 release has the same 475 tumor-and-filename specimen keys as its archived source. It adds zero such keys and supplies no newly verified independent reference panel. The versioned published study uses expert consensus and the scored expert may contribute to that consensus. Reusing specimens in another split would not supply independent confirmation of the CAMELYON17 mechanism. OfficeHome and CIFAR-10N address different image tasks. [MIDOG v3 record](https://zenodo.org/records/16044804) · [Prior dataset audit](EXPANDED_DATASET_MANIFEST.md)

| Assumed independent-unit paired SD | Units for 80% power against zero at .01 | Units for simultaneous half-width .01 |
| --- | ---: | ---: |
| .05 | 238 | 156 |
| .10 | 951 | 624 |
| .20 | 3,803 | 2,496 |
| .30 | 8,555 | 5,615 |

These are normal-approximation planning scenarios with two prespecified comparator contrasts. Worst-hospital switching, rare positives and unequal group sizes can widen the uncertainty. Even a pooled optimistic SD of .05 gives a simultaneous half-width of .0228 at 30 independent units. Units must also have enough positive and negative tissue support within each hospital. No eligible source in this cycle meets those criteria. No new outcome roles were assigned and no locked data were accessed. [Metadata totals and calculations](evidence/information_quality/report.json)
