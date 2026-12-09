# Dataset blockers

## Current feasibility · 9 December 2026 UTC

- CAMELYON17 v1.0 is restored. The reproduced official-training subset represents all 26 patients and 30 slides that match the approved training-role restriction. Expanding patch counts within this release would not add independent patients. [Dataset registry](DATASET_REGISTRY.md)
- CrowdGleason's checksum-verified annotation ZIP is available locally. Training and validation have overlapping trainee votes and lack a trusted expert reference column. The 16.2 GB raw image archive exceeds the approximately 6 GB available on this Kaggle instance. A full image download needs more capacity or an authorized split-aware route. The curated test partition remains excluded. [Official release](https://zenodo.org/records/14178894)
- The small MIDOG++ JSON release is recovered and verified. The full images are approximately 65 GB, and stable specimen grouping and role assignments require review before a detection experiment. [Author repository](https://github.com/DeepMicroscopy/MIDOGpp)
- The private Kaggle version of the earlier development outputs and caches has passed a fresh-directory restore. Benchmark source archives and restricted oracle tables are recovered separately. [Recovery checkpoint](ARTIFACT_RECOVERY.md)

## Prior intake notes

- CAMELYON17-WILDS 1.0 requires a verified input attachment or more working space. Public Kaggle listings exist but the listed mirrors have not been matched to the official version, splits, and contents.
- NuCLS multi-rater is partial. The author evaluation reference table was acquired. The raw vote and image folders exceeded the Drive folder client's 50-entry listing cap. A complete Drive export or verified release mirror is needed for full acquisition and replay verification.
- DomainBed's PACS endpoint returned HTTP 404 and the alternate archive linked by the authors required Drive sign-in. OfficeHome was acquired from its alternate author link.
- Geometry anomalies in the corrected single-rater mirror require resolution or a declared crop policy before training. Grouped splits, process isolation and pretraining overlap checks remain open.
- Encoder extraction and cross-session persistence remain pending. Neither managed storage nor public redistribution was initiated.
