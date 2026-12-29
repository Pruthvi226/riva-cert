# Phase 3 claims ledger

Each claim is tied to a saved artifact or command. Measured claims are
recomputed from result JSONs; no claim relies on an unreproducible transcript.

| # | Claim | Status | Evidence |
|---|---|---|---|
| 1 | Original RIVA and all earlier variants are preserved unchanged by Phase 3 | Verified | `git diff` adds only new methods (`riva_br*`); Phase 2 result JSONs unchanged |
| 2 | Phase 2 RIVA-CBPI improves over Original RIVA on outer worst balanced-accuracy AULC | Supported | `docs/evidence/riva_phase2.json`: +0.0366, 95% CI [+0.0239, +0.0493], p=1.7e-07, 62/80 wins |
| 3 | Phase 2 RIVA-CBPI improves over reconciled RIVA-L | Supported | `docs/evidence/riva_phase2.json`: +0.0160, 95% CI [+0.0074, +0.0246], p=3.8e-04, 56/80 wins |
| 4 | Phase 2 RIVA-CBPI beats the best non-RIVA baseline overall | Not supported | `paper/tables/riva_cbpi_contrasts.*`: tied with Entropy/Active lab and BADGE |
| 5 | The simultaneous robust certificate certifies steps on the pathology benchmark | Refuted | `docs/evidence/riva_recovery_diagnostics.json`: certified steps = 0 on all pathology runs |
| 6 | RIVA-BR preserves the posterior-integrated balanced worst-domain risk objective, with direct screening and cheap-channel gating | Verified by implementation + test | `scripts/run_riva_pathology.py`; `tests/test_research_splits.py::test_riva_phase3_cheap_variant_gates_reference_channel_and_analysis_tables` |
| 7 | RIVA-BR (`riva_br_cheap`) achieves predictive superiority over the strongest baselines | Not supported | `docs/evidence/riva_phase3.json`: mean AULC 0.6691, mean rank 10.375/27, at or above the best non-RIVA baseline in 2/8 settings; paired contrast vs Entropy/Active lab -0.0006, 95% CI [-0.0101, +0.0089], p=0.90, 36/80 wins |
| 8 | RIVA-BR (`riva_br_cheap`) improves over Original RIVA and RIVA-L | Supported | `docs/evidence/riva_phase3.json`: +0.0439 vs Original RIVA (95% CI [+0.0300, +0.0578], p=1.69e-08, 60/80 wins) and +0.0234 vs RIVA-L (CI [+0.0120, +0.0347], p=9.97e-05, 54/80 wins) |
| 9 | RIVA-BR DL-MLP confirmatory evaluation | Completed, no superiority | 320/320 DL-MLP cells (4 variants x 8 settings x 10 seeds); `riva_br_cheap` mean 0.6728, rank 5.25/23, above best baseline in 2/8 settings; vs Entropy/Active lab +0.0084 (95% CI [-0.0005, +0.0172], p=0.063, 45/80 wins) |
| 10 | RIVA-BR DL-CNN confirmatory evaluation | Not completed | 0 DL-CNN cells for Phase 3 variants |
