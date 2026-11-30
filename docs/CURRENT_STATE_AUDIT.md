# Phase 0 current-state audit · 30 November 2026 UTC

**Review gate reached.** The switch-aware point objective is generalized expected error reduction (EER). The audit bounds are conditional, and novelty and real-data feasibility remain open. The repository contains working numerical components and data preparation scripts. Current-session evidence supports the existing unit tests and runtime inventory. See [gate decision](DECISION_LOG.md) and [completion matrix](COMPLETION_MATRIX.md).

## Repository and verification

The initial checkout was clean on `main`, tracking `origin/main`. Local Git history available through all refs consisted of `7315dd8` (Initialize RIVA-Cert research and verified audit prototypes), with no tags. The review covered the tracked research specifications, ledgers, code, scripts, tests and packaging metadata. The former Minor_Project repository was absent from the inspected Kaggle directories. Historical report and slide figures remain unreconciled without their raw predictions and split records. No changes were made to the former project.

| Component | Evidence and scope |
|---|---|
| Audit bounds and channel ambiguity | [audit.py](../src/riva_cert/uncertainty/audit.py) implements rectangular Hoeffding, paired empirical Bernstein, a joint bound using baseline domain gaps, and an L1-simplex linear program. Existing tests cover five cases, including shared noise and a worst-domain switch. Audit inputs are precomputed loss matrices. Sampling independence, rounds and channel coverage are external assumptions. |
| Exact refitting component | [convex_reference.py](../src/riva_cert/models/convex_reference.py) fits a regularized multinomial head with fixed soft targets and refits observable branches, replacing an item's target for repeat annotation. Two tests exercise identity and uninformative repeat channels. The caller supplies the posterior. The protocol's noisy marginal likelihood and end-to-end budgeted acquisition remain open. |
| Data ingestion | [scripts](../scripts) provide dataset acquisition and checks, opaque OfficeHome image paths, separated label tables, and deterministic OfficeHome outer folds based on exact hashes. Five NuCLS fixture cases exercise extraction and class mapping. One OfficeHome fixture case verifies exact-hash grouping, cross-domain duplicate removal and held-out assignment. Real-data checks require the historical inputs and reports. |
| Leakage boundary | OfficeHome fold code uses sample ID, checksum and domain metadata. Raw archives and restricted tables remain possible label sources for any process with filesystem access. The oracle and evaluator namespaces are empty. Process isolation, access logging and fresh audit scheduling are pending. |
| Simulations | The runner samples fixed-model cluster losses under shared additive noise with equal branch probabilities. The two ledger JSONs are absent, so earlier numerical summaries cannot be independently checked against the original outputs in this session. The runner was inspected and no new simulation was run. |
| Training, application and paper | Training, acquisition and evaluation namespaces are scaffolds. Config and paper directories contain placeholders. No trained artifacts, API, frontend, deployment verification or submission package was found. |

`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m pytest -q -p no:cacheprovider` exited 0 with **13 passed in 1.08 s**. The default shell sandbox failed to launch because bwrap could not create a namespace. The fallback execution mode ran the checks. No training, acquisition, dataset downloads or confirmatory evaluation were run.

## Session inventory

| Check | Observed |
|---|---|
| Hardware | Four logical Xeon CPUs, 31 GiB RAM, about 29 GiB available at inspection, no swap. |
| GPU/runtime | Two NVIDIA Tesla T4s, 15,360 MiB each. Driver 580.178.04. The installed PyTorch 2.11.0+cu130 reported CUDA 13.0, available with two devices. No CUDA kernels or throughput benchmarks were run. |
| Storage | Working and input paths share a 20 GiB filesystem. Working space had 20,915,716,096 bytes free at inspection. Session persistence, extraction footprint and scratch-space needs are unverified. |
| Data and artifacts | `/kaggle/input` was empty. `/kaggle/working/datasets` and project `artifacts/`, `runs/` and `checkpoints/` were absent. Standard Hugging Face and Torch cache paths checked were absent. |
| Dependencies | Python 3.13.16, pip 26.2.2, torchvision 0.26.0+cu130, NumPy 2.1.3, SciPy 1.16.3, scikit-learn 1.6.1, pandas 2.3.3, pyarrow 23.0.1, pytest 8.4.2, PyYAML 6.0.3, Pillow 13.0.0, requests 2.34.2, beautifulsoup4 4.13.5 and gdown 5.2.2. The observed requirements file is partial and project dependencies are empty. Clean installation remains unverified. |
| Connectivity | `curl -IsS --max-time 12 https://wilds.stanford.edu/datasets/` exited 0 with HTTP 200. Large transfers and model-weight access remain untested. |

## Dataset evidence

[Dataset registry](DATASET_REGISTRY.md), [quality report](DATA_QUALITY_REPORT.md) and [dataset terms](DATASET_LICENSES.md) describe earlier work. Archive fingerprints, manifests and counts remain historical until their source files or reports are recovered.

| Dataset | Current availability and review consequence |
|---|---|
| OfficeHome | Absent. Restore the author release and verify fingerprints and terms before development. The historical report recorded 352–684 distinct audit image hashes per development domain per fold. Exact hashes alone do not establish independence or sufficient fresh audit sizes. Use as methodological evidence under the author’s noncommercial research and education terms. |
| CAMELYON17-WILDS | Absent. The documented 10.66 GB compressed release fits in currently free space by itself. Joint archive, extraction and cache capacity are unresolved. Verify release, official splits, grouping and evaluator if a read-only input is attached. The WILDS loader records CC0. |
| NuCLS single-rater | Absent. The prior inventory reports geometry anomalies and 1–18 identified patients per site before partitioning, with median six. Recover reports, verify patient and FOV partitions, and specify a crop policy. Author materials list CC0 1.0. |
| NuCLS multi-rater | Absent. Earlier work had an anchor reference only. Full vote-to-nucleus correspondence, rater roles, statuses and patient overlap must be verified before replay. |
| PACS | Absent. Historical access failures and unresolved redistribution terms leave it optional. |
