# Leakage audit

The generated single-rater manifest omits labels, and the corresponding Parquet labels are under artifacts/data_manifests/restricted. Raw source CSVs, masks, and visualizations can reveal labels and may only be accessed by data preparation or the authorized oracle/evaluator once the runtime is built. File placement alone does not isolate processes.

The manifest keeps patient, slide, FOV and source-site identifiers derived from the NuCLS source filenames. No research split has been assigned. Author split CSVs are preserved as source artifacts. Cross-partition patient, slide, FOV, hospital, hash and encoder pretraining overlap checks remain pending. Read the validation report for the observed single-vs-evaluation-reference patient overlap. Repeated RGB hashes in a nucleus-level manifest are expected within one FOV. Use distinct FOVs for duplicate detection.

OfficeHome has 9 exact-image duplicate groups crossing domains. A strict held-out domain study must predeclare how to remove or group these duplicates without using test labels.
