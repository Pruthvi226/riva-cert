# Dataset acquisition registry · 30 November 2026

## Verified noisy-channel development inputs · 9 December 2026 UTC

| Release | Verification and scope |
|---|---|
| CIFAR-10N | Pinned author revision `49df7d8a69e355470c77c1c2f2424916325a394b`. Initial source MD5 and all 50,000 original-reference label alignments checked. The side table contains 5,000 batch rows and 747 distinct worker IDs. The binary study uses 4,800 pool, 1,200 scoring and 2,000 outcome images selected using image bytes and a fixed seed. The first vote supplies a pooled annotation channel. [Author source and license](https://github.com/UCSC-REAL/cifar-10-100n/tree/49df7d8a69e355470c77c1c2f2424916325a394b) |
| MIDOG 2025 | The 426.1 MB training ZIP and CSV matched publisher MD5. Removed four rows with ambiguous identifiers. Verified mapping of 11,935 remaining crops across 475 source TIFFs and seven tumor groups. Role counts are 283 pool, 71 scoring and 121 outcome TIFFs. Third-expert votes are missing on 7,127 retained crops. The two-unit panel response represents a simulated incremental cost. [Training deposit](https://zenodo.org/records/15188326) |
| MIDOG++ | The selected CC0 TIFF `547.tiff` matched its published MD5 and six exact parent coordinates on that specimen were in bounds. Across the linked releases, 11,594 of 11,937 unique training coordinates exactly matched an annotated MIDOG++ mitosis center. The crop benchmark remains conditional atypical classification. [Selected image](https://springernature.figshare.com/articles/dataset/Untitled_Item/22691488) |

## Kaggle availability and candidate releases · 9 December 2026 UTC

The Kaggle input mount was empty when the 9 December recovery started. The current working copy contains checksum-verified OfficeHome and CAMELYON17-WILDS archives and features, plus the verified NuCLS anchor CSV. The candidate entries below describe release metadata. [Reproduction report](REPRODUCIBILITY_REPORT.md)

### Feasibility audit for the proposed extensions

[Aggregate audit output](evidence/phase0_dataset_feasibility_2026_12_09.json)

| Release | Verified feasibility |
|---|---|
| CAMELYON17-WILDS 1.0 (CC0) | Metadata-only counts in official split 0 give hospitals 0, 3 and 4 respectively 7, 10 and 9 patients, with ten slides each. All 26 patients and all 30 slides appear in the existing 3,328-patch development subset. The full permitted input has 302,436 patches. No outer labels were read. [Official loader](https://raw.githubusercontent.com/p-lambda/wilds/main/wilds/datasets/camelyon17_dataset.py) |
| CrowdGleason v1 (CC BY 4.0) | Publisher MD5 `7dc40c923f77a251ae564977647938b1` matched `Annotations.zip`. Only `train.csv` and `val.csv` were opened. The 13,824 and 2,327 unique patch filenames have 30,343 and 4,789 recorded trainee votes, respectively. All 21 rater pairs co-occur in both splits, with minimum pair overlap 1,317 in training and 165 in validation. Neither development member has a trusted reference field. The author reports 783 WSIs jointly across the two development partitions. Patient grouping and dependence of assignment still need validation before a replay. [Deposit and annotation definitions](https://zenodo.org/records/14178894) |
| MIDOG++ | The CC0 reference JSON (2,759,851 bytes) was downloaded and matched publisher MD5 `686c91bcabcc079a000a5be13cc2f542`. A representative image shard is also CC0 and has 138,145,400 bytes. The full collection is approximately 65 GB. A feasible staged experiment needs a predeclared specimen-level split and detection candidate definition independent of held-out object locations. [JSON release](https://springernature.figshare.com/articles/dataset/MIDOG_database_as_JSON_format/23531121) · [Representative image shard](https://springernature.figshare.com/articles/dataset/Untitled_Item/22691488) |
| CIFAR-10N | The CC BY-NC 4.0 annotation release documents three human submissions per training image, an original reference label, and batch-level encrypted worker IDs and work durations. Verify role isolation and image-order correspondence before replay. This can serve as a supplementary annotation study with a separately declared domain structure if needed. [Author release](https://github.com/UCSC-REAL/cifar-10-100n) · [License](https://github.com/UCSC-REAL/cifar-10-100n/blob/main/LICENSE.md) |
| Gleason2019 | The challenge's data page lists separate training and test tissue microarray cores and up to six pathologist maps. Review original registration and release terms, patient grouping and map correspondence before acquisition. [Official data page](https://gleason2019.grand-challenge.org/Register/) |

| Dataset | Release and terms | Implication for the review |
|---|---|---|
| CAMELYON17-WILDS | WILDS 1.0, CC0 per the official loader. [Pinned archive and split definition](https://raw.githubusercontent.com/p-lambda/wilds/main/wilds/datasets/camelyon17_dataset.py) | Primary pathology classification benchmark. Restore or stream only through authorized Kaggle sources and preserve the official-role and patient boundaries. |
| NuCLS | Author releases for single- and multi-rater data. [Recorded terms](DATASET_LICENSES.md) | The five-patient multi-rater anchor release supports exploratory agreement analysis. Check original vote correspondence and assignment before choosing an identifiable model. |
| OfficeHome | Author archive with noncommercial research and education terms. [Author release](https://www.hemanthdv.org/officeHomeDataset.html) | Supplementary classification benchmark for cost and class-coverage comparisons. |
| MIDOG++ | Author Figshare distribution via `Setup.ipynb`. The full image collection is about 65 GB per the repository. Check terms on the selected Figshare items. [Authors' repository](https://github.com/DeepMicroscopy/MIDOGpp) | The full image collection exceeds the current 20 G working capacity. This is a detection benchmark with consensus annotations. Assess staged case selection and access to individual votes before considering replay. |
| MIDOG 2025 atypical classification | The CC BY-NC 4.0 training deposit lists a 426.1 MB ZIP and a separate CSV. [Versioned release](https://zenodo.org/records/15188326) | It covers MIDOG++ objects with a blinded majority-vote result. Group overlapping cases across releases and check whether individual votes are available before assigning a calibration role. [Challenge datasets](https://midog2025.deepmicroscopy.org/datasets) |
| BRACS ROI | The paper describes registration, acceptance of dataset terms and FTP access. Confirm the current terms at registration. [Data availability](https://academic.oup.com/database/article/doi/10.1093/database/baac093/6762252) | Candidate for patient-grouped ROI classification. BRACS filenames can encode the class, so neutralize planner-visible identifiers before using them for selection. |
| PACS | The original project and DomainBed list the benchmark. Image redistribution terms remain open. [Author project](https://dali-dl.github.io/project_iccv2017.html) · [DomainBed](https://github.com/facebookresearch/DomainBed) | Supplementary domain-generalization classification once the release and terms are verified. |
| RxRx1-WILDS | WILDS 1.0, 7,407,885,783 compressed bytes, CC BY-NC-SA 4.0 per its loader. [Pinned archive and split definition](https://raw.githubusercontent.com/p-lambda/wilds/main/wilds/datasets/rxrx1_dataset.py) | Supplementary shifted microscopy classification. The experimental units have experiment, plate, well and site metadata. |
| iWildCam-WILDS | WILDS 2.0, 11,957,415,473 compressed bytes, CDLA-Permissive-1.0 per its loader. [Pinned archive and split definition](https://raw.githubusercontent.com/p-lambda/wilds/main/wilds/datasets/iwildcam_dataset.py) | Optional transfer benchmark with camera-trap locations and sequences. Check working capacity on its own before staging. |

## Historical acquisition status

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

## Recovery on 5 December 2026 UTC

OfficeHome was restored to the same fingerprint and encoded with ImageNet ResNet-50 V2 in 31 checked feature shards. The WILDS-pinned CAMELYON17 archive was restored to `datasets/wilds/camelyon17_v1.0.tar.gz` with publisher SHA-256 `9895fa1f425cf4bc3454ca48dc18bd0a861c893d22df2b80cbd0d0e6d9cfe0b0`. A metadata-sampled development subset from official training hospitals contains 3,328 decoded patches, 26 patients and 30 slides, with two disjoint scoring and two disjoint outcome patients in each hospital. See `artifacts/camelyon17_development/subset.json`. [WILDS loader](https://raw.githubusercontent.com/p-lambda/wilds/main/wilds/datasets/camelyon17_dataset.py) · [Publisher checksum](https://huggingface.co/datasets/pangwei/wilds-camelyon17/blob/main/camelyon17_v1.0.tar.gz)

The public NuCLS anchor table was recovered to `datasets/nucls-multi-reference/anchors.csv` with SHA-256 `c648f5efa8c1461624721d5b1810fc5d233f89171aa6f69e67a37c4df6c8af9c`. The aggregate inventory covers 1,358 anchors, 54 fields of view, five patients and 38 rater columns. The full correspondence and independent reference evidence for replay remain open. [Experimental findings](EXPERIMENTAL_FINDINGS.md)
