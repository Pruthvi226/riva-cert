# RIVA Phase 4 — Stage 2: Counterfactual Oracle Attribution

**Artifact:** `docs/evidence/riva_phase4_stage2.json`
**Script:** `scripts/analyze_riva_phase4_stage2.py` (run: `.venv/bin/python scripts/analyze_riva_phase4_stage2.py`)
**Scope:** 3 settings (`camelyon17__phikon`, `camelyon17__dinov2`, `pcam__dinov2`) × 3 development seeds (0, 1, 2) × 2 acquisition rounds (early = checkpoint budget 90 / 40; mid = 180 / 80) = **18 conditions**. All evaluation uses **development splits only** (inner domains); no outer label or outer metric is read.

## Protocol

1. Replay the saved `riva_br_cheap` trajectory to the checkpoint state (observations verified against the saved `.npz`; replay dev-Brier difference = **0.0** in all 18 conditions).
2. From that common state, rank legal actions `(item, channel)` by three policies:
   - `riva_br_cheap`: its own cheap-only Laplace posterior risk-reduction screen (validation: the action actually chosen next by the saved trajectory appears at screen rank 6–29, always inside the policy's top-32 shortlist);
   - `Entropy`: predictive entropy divided by action cost (both channels);
   - `BADGE`: distance to the nearest labelled item in the gradient-embedding space `(q − e_argmax) ⊗ x`, divided by action cost.
3. Take the union of each policy's top-50 actions (93–138 unique actions per condition) and, for **each** action, clone the state, draw the realized observation from the seeded oracle, perform a **fresh refit** from scratch, and compute the realized counterfactual gain in `worst-inner-domain balanced accuracy` on the development splits.
4. Report Spearman rank correlation between each policy's score and realized gain, top-50 realized gains, and top-10 disagreements with domain, true class, 5-NN outlier distance and patient/slide overlap with already-labelled items.

## Results

### 1. Single-step counterfactual gain is near zero and uncorrelated with every policy score

| Policy | Spearman ρ (score vs realized dev gain), mean ± sd over 18 conditions | Top-50 mean gain | Fraction of top-50 with positive gain |
|---|---|---|---|
| `riva_br_cheap` | **0.010 ± 0.195** | +0.0011 | 0.44 |
| Entropy | **0.029 ± 0.101** | +0.0008 | 0.51 |
| BADGE | **0.003 ± 0.114** | +0.0010 | 0.54 |

No policy's acquisition score predicts the one-step fresh-refit gain in worst-domain dev balanced accuracy; the realized gains are of order 10⁻³, smaller than seed-to-seed variation. The Phase 3 gap therefore does **not** arise from greedy one-step misranking on development splits: it accumulates over the trajectory (late-budget collapse in Stage 1), so variant selection must be judged on multi-step trajectories rather than single-step surrogate gain.

### 2. Top-10 disagreements (`docs/evidence/riva_phase4_stage2.json` → `disagreements`)

Pooled over 18 conditions (10 candidates per side per condition):

| Disagreement set | Mean realized gain | Positive fraction | Minority-class frac. | 5-NN outlier percentile | Same-patient overlap | Reference-channel frac. |
|---|---|---|---|---|---|---|
| Entropy-high / BR-low | +0.0012 | 0.52 | 0.35 | 0.52 | 1.00 | 0.00 |
| BR-high / Entropy-low | +0.0012 | 0.44 | 0.43 | 0.64 | 1.00 | 0.00 |
| BADGE-high / BR-low | +0.0010 | 0.55 | 0.38 | 0.63 | 1.00 | 0.00 |
| BR-high / BADGE-low | +0.0012 | 0.44 | 0.43 | 0.64 | 1.00 | 0.00 |

Breakdown by setting (BR-high vs Entropy-low):

| Setting | Minority frac. (Ent-high / BR-high) | 5-NN pct. (Ent-high / BR-high) | Mean gain (Ent-high / BR-high) |
|---|---|---|---|
| CAMELYON17/phikon | 0.40 / 0.27 | 0.45 / 0.52 | −0.0008 / −0.0005 |
| CAMELYON17/dinov2 | 0.15 / 0.52 | 0.61 / 0.78 | +0.0037 / +0.0046 |
| PCam/dinov2 | 0.50 / 0.52 | 0.52 / 0.62 | +0.0005 / −0.0005 |

### 3. Domain allocation

`riva_br_cheap`'s top-50 candidates are strongly concentrated in a single inner domain on the worst setting: on `CAMELYON17/phikon` the largest-domain share is **0.64** for BR vs **0.46** for Entropy and **0.49** for BADGE (on `CAMELYON17/dinov2` 0.48 vs 0.45 / 0.43). On the pooled BR-high disagreements, domain 4 supplies the largest count on the phikon setting. This is direct evidence of noisy single-domain focus (worst-domain oscillation) in the hard-ranking candidate set.

### 4. Patient/slide overlap and feature-space density

- **Patient/slide overlap is saturated at 1.00** in all 18 conditions and all disagreement sets: by the early budget every candidate's patient group already has at least one labelled item on CAMELYON17 (18 pool patients). In addition, the PCam and MHIST manifests carry `group = −1` for every row (no patient/slide identifier in those datasets), so patient-level repulsion is **not a measurable differentiator** and cannot explain the gap.
- `riva_br_cheap`'s high-ranked candidates sit at a **higher 5-NN outlier percentile** than Entropy-high candidates on both CAMELYON17 encoders (0.52 vs 0.45 on phikon; 0.78 vs 0.61 on dinov2) and on PCam (0.62 vs 0.52). BR is biased toward low-density, outlier-like patches, which is consistent with spending late budget on ambiguous/artefact-like regions, though the single-step gains remain indistinguishable from zero.

## Gate — attribution of the residual gap

The Stage 1–2 evidence attributes the residual Phase 3 deficit to, in order:

1. **Primary — objective/decision mismatch (class imbalance × loss alignment).** Stage 1 shows `riva_br_cheap` achieves **better** worst-domain Brier than Entropy/BADGE on `CAMELYON17/phikon` (0.2066 vs 0.2206/0.2158) yet **worse** worst-domain minority recall (final 0.122 vs 0.326/0.263). Stage 2 shows its candidates are already minority-enriched (43% vs 35% in disagreements) and single-step dev gains are zero — the failure is not failure to sample minority patches but optimizing a balanced-Brier surrogate instead of the balanced-accuracy decision target. Supports **`riva_br_bal`**.
2. **Secondary — worst-domain focus instability.** Top-50 domain concentration 0.64 vs 0.46 on `CAMELYON17/phikon`; hard max in the robust risk produces noisy single-domain switching. Supports **`riva_br_lse`**.
3. **Tertiary — low-density / artefact-like candidate bias.** Higher 5-NN outlier percentile of BR-high candidates on both CAMELYON17 encoders and PCam. Supports **`riva_br_epi`** (k-NN density gate).
4. **Excluded — patient/slide redundancy.** Saturated overlap at early budget and missing patient metadata on PCam/MHIST. **`riva_br_div`** is expected to be inert; it is implemented as an isolated control for completeness and will be dropped if its paired dev-split gain is not consistently positive.

Proceeding to Stage 3 with all four isolated variants ablated on development seeds against `Original RIVA`, `riva_lap`, `riva_br_cheap`, `Entropy`, and `BADGE`.
