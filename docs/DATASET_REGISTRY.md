# Dataset acquisition registry · 30 November 2026

| Dataset | Downloaded | Verified | Samples | Domains | Storage | Research-ready |
|---|---|---|---:|---:|---:|---|
| CAMELYON17-WILDS 1.0 | No | Official URL and archive size checked | — | — | 0 acquired | BLOCKED |
| NuCLS single-rater corrected mirror | Yes | CRC, dimensions, hashes, FOV match and row count | 59,485 nuclei | 18 tissue-source sites | 1,612,704,540 bytes including ZIP and original extracted files | PREPROCESSED inventory; grouped splits and geometry policy pending |
| NuCLS multi-rater evaluation | Partial | Reference CSV SHA-256 and anchor schema | 1,358 nucleus anchors | — | 2,863,336 bytes | BLOCKED for complete replay |
| PACS | No | Author archive located and access tested | — | — | 0 acquired | BLOCKED |
| OfficeHome | Yes | Archive CRC and all images decoded | 15,588 images | 4 | 2,313,183,891 bytes including archive and image copies | PREPROCESSED inventory; duplicate policy and splits pending |
| Full CAMELYON17 WSIs | No | Optional source identified | — | — | 0 acquired | NOT STARTED |
| CR-PathNarratives | No | Optional primary publication identified | — | — | 0 acquired | NOT STARTED |

Acquired sources reside in /kaggle/working/datasets under nucls-single, nucls-multi-reference, and officehome. Release fingerprints are the archive SHA-256 or reference SHA-256 in the validation reports. No persistent Kaggle copy was created. See DATASET_LICENSES.md for terms and DATA_QUALITY_REPORT.md for annotation types and limitations. NuCLS enables nuclei classification and label replay when the complete assets are available. OfficeHome supports non-pathology cross-domain classification.

[WILDS official loader](https://raw.githubusercontent.com/p-lambda/wilds/main/wilds/datasets/camelyon17_dataset.py) · [NuCLS single-rater](https://sites.google.com/view/nucls/single-rater) · [NuCLS multi-rater](https://sites.google.com/view/nucls/multi-rater) · [PACS](https://dali-dl.github.io/project_iccv2017.html) · [OfficeHome](https://www.hemanthdv.org/officeHomeDataset.html) · [Full CAMELYON17](https://camelyon17.grand-challenge.org/Data/) · [CR-PathNarratives](https://ir.pku.edu.cn/handle/20.500.11897/671227)

## Recovered OfficeHome release

The author archive was recovered to the ignored workspace path `datasets/officehome/OfficeHomeDataset_10072016.zip`. Its SHA-256 is `4b3ee939c181e508109064c484d59bcff0386bdf15960e8d11305ee5c4bb81ff`. Decoding verified 15,588 images and 65 classes across four domains. The seed-42 fold report excluded 21 images from nine cross-domain exact-hash groups. The generated manifests and labels remain local under `artifacts/data_manifests`. Session persistence is pending.
