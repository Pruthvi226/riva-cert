# Phase 4B Execution Plan — Multi-Channel Pathology Predictive Superiority

Branch `research/pathology-phase4b-mc-superiority`. Protocol: `docs/RIVA_PHASE4B_PROTOCOL.md`
(config SHA-256 `59a45640b7f71126ffe3ed899fb5f297f8ac59f256a2d6119f774406806cd191`, Amendment A1).

| # | Step | Status |
|---|------|--------|
| 1 | Branch + audit + CAMELYON17 dev gate from artifacts | done (earlier runs) |
| 2 | Dataset acquisition: 4 archives md5-verified; NuCLS provenance | done (earlier runs) |
| 3 | Config locked + protocol gates (Amendment A1: cg budgets start at 15; leakage-safe cg outer 2,806+2,122) | done |
| 4 | Tests (budget grid, equal spend, staging integrity) | done — 55 passed, 1 skipped → 55 passed after A1 |
| 5 | Analyzer gates aligned to locked protocol | done (earlier runs) |
| 6 | MHIST r3/r5 sweep complete (1,800/1,800 cells) | done (earlier runs) |
| 7 | CrowdGleason staging + PHIKON features | done — 21,079 rows staged; `crowdgleason__phikon.npy` (21079, 1280) verified |
| 8 | CrowdGleason dev sanity gate, then locked cg_r3/cg_r5 sweeps (25 seeds × 18 methods × 2) | dev gate measured FAIL (protocol §6); cg_r3 450/450, cg_r5 450/450 |
| 9 | Analyzer on complete sweeps; evidence/tables/figures export | done — 3,600/3,600 cells; Gate 1 true, Gate 2 false (cg), Gate 3 true, Gate 4 false; superiority **false**; 4 figures visually inspected |
| 10 | Results doc + CLAIMS_LEDGER + final pytest + commit (+push) | done — results/ledger rewritten for 8 settings; 55 passed; committed (+pushed) |

## Measured fixes this run (2026-12-30)

- Staging decode switched to JPEG draft scaling (`scripts/prepare_riva_phase4b_multichannel.py`):
  21,079 rows in 22 s wall (12 workers), deterministic BLAKE2b 63-bit slide group IDs.
- CrowdGleason outer test now excludes 120 patches from 42 source-split WSIs that also appear in
  pool/dev (leakage-safe; manifest roles: pool 13,824 / dev 2,327 / outer 2,806 CG + 2,122 SICAPv2).
- `cg_r3`/`cg_r5` first checkpoint set to 15 = `initial_per_domain` (runner starts with 15 cheap
  labels; a 45 first budget deadlocked expert-only policies — caught by the locked budget test).
- Feature extraction made block-checkpointed (`RIVA_EXTRACT_BLOCK`, `.parts_*` resumable) after
  repeated VM restarts; single-process 8-thread mode chosen (10×O(2 GB) workers were OOM-killed).

## Verification log

- 2026-12-30: `pytest -q` 55 passed (after staging fixes); `py_compile` OK for both scripts.
- 2026-12-31: analyzer run on all 8 settings (3,600 cells, bootstrap 2000): gate 1/2/3/4 = true/false/true/false, `overall_superiority_declared: false`; figures `riva_p4b_{aulc,gap_to_best,budget_curves,channel_allocation}.png` visually inspected; full `pytest -q` on final code: 55 passed, 2 warnings (scipy).
