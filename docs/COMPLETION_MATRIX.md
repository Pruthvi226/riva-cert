# Completion matrix

## 5 December 2026 UTC

| Deliverable | State | Evidence |
|---|---|---|
| Phase 0 empirical review | Approved in decision log | Established robust EER chosen as a comparator. [Decision log](DECISION_LOG.md) |
| Methodology and mathematical checks | Verified components, broader contribution open | Exact cost decomposition and complementary local design example. New low-cost cross-fit policy tested in pathology development. [Findings](EXPERIMENTAL_FINDINGS.md) |
| Real-data experimentation | Two completed development experiment families | Fingerprinted OfficeHome and CAMELYON17 subsets, paired budget ledgers and stored model parameters. Confirmatory transfer and original DAPA comparison remain open. [Ledger](EXPERIMENT_LEDGER.csv) |
| Numerical optimization | Measured under stated configurations | Gradient and Newton versus exact refits. Dense and matrix-free agreement, timing and memory at widths 32, 64 and 96. [Findings](EXPERIMENTAL_FINDINGS.md) |
| Working prototype | Local clean-channel workflow verified | FastAPI, React and SQLite. Browser and API tests exercise purchased labels, refitting, metric reporting and budget limits. [Setup](../README.md) |
| Reproducibility | Development commands and local source package verified | [Resume](RESUME.md). External artifact persistence and independent clean-environment reproduction remain open. |
| Applied scientist portfolio | Case-study draft | [Portfolio](PORTFOLIO.md) |
| Journal submission | Draft only | [Manuscript](../paper/manuscript.md) and [confirmatory protocol draft](PREREGISTRATION_DRAFT.md). Outer authorization and confirmatory experiments remain open. |

## 30 November historical snapshot

| Deliverable | State | Evidence or remaining work |
|---|---|---|
| Phase 0 documents and gate | Ready for review | [Audit](CURRENT_STATE_AUDIT.md), [upgrade plan](UPGRADE_PLAN.md), [risk register](SCIENTIFIC_RISK_REGISTER.md) and [decision log](DECISION_LOG.md). |
| Prior-art comparison | Partial | Generalized EER identity verified algebraically. Broader citation and implementation review open. [Novelty matrix](NOVELTY_MATRIX.md) |
| Data access and verification | Historical evidence only for real data | OfficeHome and NuCLS were documented previously. No local reports or assets at the recorded paths. Existing ingestion and split fixtures pass. |
| Exact refitting | Component verified | Fixed-soft-target refits and sample-level Brier vectors. Full noisy likelihood, oracle, budgets and integration pending. |
| Audit bounds | Component verified | Conditional derivations and five unit tests. Historical simulation JSONs missing. Real audit feasibility and channel coverage open. |
| Frozen feature and training pipeline | Pending | No data, embeddings, trained classifiers or predictive metrics available in this session. |
| Approximation and baseline suite | Pending | Numerical benchmarking, policy implementations and matched acquisition runs remain open. |
| Pilot and statistical evaluation | Pending | Protocol is draft. No locked test analysis, effect estimates or acquisition studies. |
| Prototype, APIs and deployment | Pending | No frontend, backend, demo or verified deployment. |
| Reproducibility, manuscript and portfolio | Pending | Observed runtime and passing tests recorded. Clean installation, run reproduction, manuscript and portfolio remain open. |

| Acceptance level | Verdict | Remaining evidence |
|---|---|---|
| Applied science prototype | Incomplete | Real trained model, exact budgeted acquisition, benchmarked policies, leakage tests, and an end-to-end artifact-backed demo. |
| Strong research | Incomplete | Matched multi-seed experiments, closest competitors, independent-cluster analyses, approximation benchmarks, ablations and failure analysis. |
| Journal submission | Unready | Defensible contribution, completed literature review, valid locked evidence, manuscript and venue-specific checks. |
