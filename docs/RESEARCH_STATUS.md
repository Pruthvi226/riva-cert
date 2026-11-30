# Research status · 30 November 2026 UTC

| Workstream | Status |
|---|---|
| Phase 0 prior art | IN PROGRESS. Switch-aware point rule equivalent to generalized EER. New certificate claim unestablished. |
| Phase 1 statistical formulation | TESTED on synthetic fixed branch losses. Coverage proof conditional on fixed models, independent clusters and channel-set inclusion. |
| Phase 2 engineering | IN PROGRESS. Audit prototype, L1 simplex solver, synthetic runner and tests. |
| Phase 3 datasets | OfficeHome exploratory label-blind outer folds verified. NuCLS and CAMELYON17 limitations in BLOCKERS.md. |
| Phase 4 onward | NOT STARTED for confirmatory research. |

Run tests from the project root with `PYTHONPATH=src python -m pytest -q`. Recreate the latest simulation with `PYTHONPATH=src python scripts/run_theory_checks.py --output artifacts/paired_audit/seed42_joint.json`. Recreate exploratory OfficeHome folds with `python scripts/build_data_manifests.py`. All three commands were executed. The exploratory fold rule removes all samples in cross-domain exact-hash groups and assigns the other hash groups to development roles using a deterministic seeded hash. Held-out domains are identified entirely through metadata.

At 512 clusters per domain, the combined bound certified gains in 100% of shared-noise trials and 3.3% of worst-domain-switch trials. Rectangular rates were 0% and 39.7%, respectively, and paired rates were 100% and 0%. At 2,048 clusters both rectangular and combined certified gains in all worst-domain-switch trials, while the paired bound remained nonpositive. All three lower bounds covered in all trials under this controlled noise model. The harmful scenario produced no positive certificates. These are simulation frequencies under the recorded scenarios and do not estimate power on the real benchmarks.

The convex exact-refit reference is implemented and tested for identity and uninformative repeat channels. It uses fixed soft targets. The full noisy likelihood and scalable approximations remain pending. Final test suite result was 13 passed.
