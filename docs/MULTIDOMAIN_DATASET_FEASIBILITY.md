# Multi-domain dataset feasibility

Eligibility was checked before acquisition. Counts below distinguish source coverage from admitted units. Official test partitions and the existing independent pathology protocol remain locked.

| Source and version | Grouping, domains and primary label | Feasibility |
| --- | --- | --- |
| Cleaned DomainNet | Six publisher visual domains. Original object categories define the frozen mammal-versus-vehicle contrast. An image fingerprint cluster contributes at most one observation. There are 409,832 official training paths, including 51,063 binary-task paths before sampling. | Training-only internal pooled, scoring and outcome roles. The selected training images are audited for cross-role and cross-domain overlap. Official test rows stay outside the manifest. [Publisher](https://ai.bu.edu/DomainNet/) |
| iWildCam 2022 | 201,399 training images, 36,292 camera sequences and 323 reported training locations. Animal presence uses non-human annotations and the empty category. | Only one location meets the frozen gate of at least 120 label-bearing sequences per class. Six are required. No image features, held-out location outcomes or comparative replay were used. [Official release](https://lila.science/datasets/iwildcam-2022/) |
| Patho-Bench, TCGA and CPTAC | Candidate endpoints include lung histologic subtype and colorectal MSI. Public GDC lung project metadata yield 585 LUAD cases across 34 barcode site codes and 504 LUSC cases across 35 codes. There are zero shared codes in this query. | The raw barcode site codes do not support the frozen two-class-per-domain task. A reconciled institution crosswalk and verified linked images would be needed to evaluate a different site definition. No clinical outcome split or image asset was admitted. [Task source](https://huggingface.co/datasets/MahmoodLab/Patho-Bench) · [Genomic Data Commons](https://portal.gdc.cancer.gov/) · [NCI proteomics](https://dctd.cancer.gov/data-tools-biospecimens/data) |
| CAMELYON16 and CAMELYON17 whole slides | The publisher supplies de-identified slides and slide or lesion-level references, with patient and center linkage for CAMELYON17. Some slides supply WILDS patches. | No verified new four-site, patient-disjoint patch task was assembled. Whole-slide diagnosis is a separate endpoint and a slide-level result cannot assign the label of an arbitrary patch. The reused six-patient WILDS control was carried forward from prior evidence. [Source slides](https://camelyon17.grand-challenge.org/Data/) · [WILDS protocol](https://proceedings.mlr.press/v139/koh21a.html) |
| Five chest radiography candidates | Patient and study keys, frontal-view eligibility and an explicitly harmonized disease finding would be required. Report-derived labels and radiologist consensus are different reference regimes. | Dataset licenses and dataset-specific access reviews are required. MIMIC-CXR-JPG and VinDr require PhysioNet credentialed access. No compatible authorized multi-source cohort was verified or trained. [CheXpert](https://aimi.stanford.edu/datasets/chexpert-chest-x-rays) · [MIMIC](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) · [PadChest](https://bimcv.cipf.es/bimcv-projects/padchest/) · [NIH](https://nihcc.app.box.com/v/ChestXray-NIHCC) · [VinDr](https://physionet.org/content/vindr-cxr/1.0.0/) |
| MIDOG25 | Seven tumor domains, 283 pool, 71 scoring and 121 outcome specimens in the admitted replay. Recorded votes and panel-derived references. | Continued as a recorded-response control. The corrected release yields zero new specimen keys. [Prior group audit](INDEPENDENT_GROUP_FEASIBILITY.md) |
| CIFAR-10N and OfficeHome | CIFAR has 46,800 pool, 1,200 scoring and 2,000 outcome images in one task domain. OfficeHome outcome has 979 deduplicated images across three domains. | Continued as controls. CIFAR has near-saturated separability and OfficeHome has rare-class support of five, one and four in its outcome domains. [Previous audit](EXPANDED_DATASET_MANIFEST.md) |

The metadata and final image-level support ledger records the selected class counts, pool/scoring/outcome roles and fingerprints. No independent confirmation group was opened. [Aggregate data audit](evidence/multidomain/report.json)

## DomainNet after image audit

| Domain | Pool groups, vehicle / mammal | Scoring groups | Outcome groups |
| --- | ---: | ---: | ---: |
| Clipart | 933 / 874 | 212 / 204 | 300 / 282 |
| Infograph | 892 / 889 | 206 / 205 | 287 / 289 |
| Painting | 958 / 1,100 | 218 / 248 | 309 / 354 |
| Quickdraw | 1,240 / 1,116 | 280 / 252 | 400 / 360 |
| Real | 1,240 / 1,111 | 278 / 252 | 400 / 358 |
| Sketch | 1,183 / 979 | 269 / 220 | 375 / 318 |

The final manifest has 12,515 pool, 2,844 scoring and 4,032 outcome images. The GPU decoded 19,567 images and the audit retained 19,391, removing 176. There were no identical decoded RGB rows. The perceptual screen found 94 overlapping clusters, including 17 cross-domain clusters, and removed 136 rows for cross-role or cross-domain membership. The remaining removals collapse consistent same-role clusters. Aggregate measured encoder wall time was 423.86 seconds, with overlapping jobs. The eligible pool is smaller than the 100,000-image planning target. [Image and role audit](evidence/multidomain/report.json)
