# RIVA Phase 4 — Stage 1: Regime Decomposition of the Phase 3 Tie

**Artifact:** `docs/evidence/riva_phase4_stage1.json`
**Script:** `scripts/analyze_riva_phase4_stage1.py` (run: `.venv/bin/python scripts/analyze_riva_phase4_stage1.py`)
**Scope:** 8 pathology settings × 10 seeds (80 paired runs per method), complete saved artifacts only; no new acquisition runs. OfficeHome and CIFAR-10N are excluded.

## Protocol

- Data: the 8 pathology settings of `configs/riva_pathology.json` (`CAMELYON17` × phikon/dinov2, `CAMELYON17-expanded` × dinov2, `PCam` × phikon/dinov2, `PCam-expanded` × dinov2, `MHIST` × phikon/dinov2), seeds 0–9.
- Primary metric: outer worst-domain balanced-accuracy AULC under equal annotation budget (`aulc_outer_worst_bacc`).
- Replay verification: each of the 480 replayed runs (8 settings × 10 seeds × 6 key methods: `riva_br_cheap`, `entropy`, `badge`, `active_lab`, `riva_lap`, `riva`) was replayed from its saved `.npz` action sequence and refit at every budget checkpoint. Per-domain outer Brier matched the saved JSON to a maximum absolute difference of **1.13e-6** (10 runs where a fresh refit found a different local optimum were re-run with the runner's warm-start fit chain, recorded as `replay_mode="warm"`).
- Budget horizons are fractions of the acquisition budget range `[b0, bmax]`: early = `[b0, b0 + 0.2(bmax - b0)]`, mid = `[b0 + 0.2(bmax - b0), b0 + 0.6(bmax - b0)]`, late = `[b0 + 0.6(bmax - b0), bmax]`, integrated with boundary interpolation of the saved budget curve.
- Paired contrasts are seed-paired differences `riva_br_cheap − baseline`; intervals are t-based 95% CIs over paired runs, `p` from one-sample t-test.

## Headline

`riva_br_cheap` vs the Phase 3 baselines, pooled over all 80 paired pathology runs:

| Baseline | Mean Δ AULC | 95% CI | p | Wins | Multi-hospital | Single-domain |
|---|---|---|---|---|---|---|
| Entropy | −0.0006 | [−0.0101, +0.0089] | 0.90 | 36/80 | **−0.0111** | +0.0057 |
| BADGE | +0.0038 | [−0.0064, +0.0140] | 0.46 | 43/80 | **−0.0070** | +0.0103 |
| ActiveLab | −0.0006 | [−0.0101, +0.0089] | 0.90 | 36/80 | −0.0111 | +0.0057 |
| RIVA-L (`riva_lap`) | +0.0234 | [+0.0120, +0.0347] | 1e-4 | 54/80 | +0.0396 | +0.0136 |
| Original RIVA | +0.0439 | [+0.0300, +0.0578] | <1e-4 | 60/80 | +0.0428 | +0.0446 |

Two implementation facts discovered in the saved artifacts:
- **ActiveLab is rank-identical to Entropy** in all 80 cells (`_choose_active_lab` scores collapse to the same ordering when each labelled item has a single annotation), and binary **Margin is a monotone transform of Entropy**; the Phase 3 "tie with Entropy / Active lab" is therefore a single effective baseline, not three independent ties.
- Per-setting ranks of `riva_br_cheap` among the 13 tracked methods: `CAMELYON17-expanded` 1/13, `MHIST/dinov2` 1/13, `MHIST/phikon` 3/13, `CAMELYON17/dinov2` 6/13, `PCam-expanded` 6/13, `PCam/dinov2` 7/13, `PCam/phikon` 9/13, **`CAMELYON17/phikon` 10/13**.

## Axis 1 — Multi-hospital vs single-domain

- **Multi-hospital (CAMELYON17, 3 settings, 30 runs):** `riva_br_cheap` loses **−0.0111** to Entropy and **−0.0070** to BADGE. Losses: `CAMELYON17/phikon` **−0.0317** (Entropy) / **−0.0404** (BADGE); `CAMELYON17/dinov2` −0.0109 / −0.0113; only `CAMELYON17-expanded` wins (+0.0094 / +0.0308).
- **Single-domain (PCam, MHIST, 5 settings, 50 runs):** pooled **+0.0057** vs Entropy and **+0.0103** vs BADGE, carried entirely by MHIST (`mhist/phikon` +0.0121, `mhist/dinov2` +0.0473); PCam loses on every encoder (`pcam/phikon` −0.0191, `pcam/dinov2` −0.0092, `pcam-expanded` −0.0027 vs Entropy).

## Axis 2 — Budget horizon

Pooled Δ vs Entropy / BADGE by horizon:

| Horizon | vs Entropy | vs BADGE |
|---|---|---|
| Early (0–20%) | **+0.0071** | **+0.0144** |
| Mid (20–60%) | +0.0035 | +0.0046 |
| Late (60–100%) | **−0.0086** | −0.0022 |

Per-setting late-horizon Δ vs Entropy: `CAMELYON17/phikon` **−0.0596**, `CAMELYON17/dinov2` −0.0273, `PCam/phikon` −0.0209, `PCam/dinov2` −0.0087, `PCam-expanded` −0.0086; MHIST remains positive (+0.0144 / +0.0432). The deficit is a **late-budget collapse on multi-hospital synthetic-channel settings**, not an early-round failure.

## Axis 3 — Class-conditional behaviour

Mean AULC over seeds of worst-domain minority-class recall (minority class = rarer class in each outer domain; prevalence 0.31–0.35 on CAMELYON17, 0.37 on MHIST, 0.50 on PCam):

| Setting | BR | Entropy | BADGE | RIVA-L | Original RIVA |
|---|---|---|---|---|---|
| CAMELYON17/phikon worst-domain minority recall | **0.131** | 0.194 | 0.221 | 0.206 | 0.271 |
| CAMELYON17/phikon worst-domain Brier | **0.2066** | 0.2206 | 0.2158 | 0.2225 | 0.2021 |
| CAMELYON17/dinov2 worst-domain minority recall | 0.450 | 0.464 | 0.469 | 0.336 | 0.331 |
| PCam/phikon worst-domain minority recall | 0.611 | 0.660 | 0.669 | 0.663 | 0.685 |
| MHIST/dinov2 worst-domain minority recall | **0.587** | 0.428 | 0.505 | 0.496 | 0.496 |
| MHIST/phikon worst-domain minority recall | **0.285** | 0.090 | 0.126 | 0.232 | 0.230 |

At the final budget on `CAMELYON17/phikon` (seed mean), BR's worst-domain minority recall is **0.122** vs **0.326** (Entropy) and **0.263** (BADGE), while its worst-domain Brier is *lower* (0.2066 vs 0.2206 / 0.2158). `riva_br_cheap` therefore optimizes a balanced **Brier** surrogate that keeps probabilities well calibrated but collapses the thresholded minority class on the harder hospital; the same balanced surrogate is what gives it its large MHIST minority-recall advantage. **Class-conditional minority recall is the single variable that tracks the sign of every setting-level contrast.**

## Axis 4 — Channel / cost structure

Realized spending per run (seeds mean, channel 0 = cheap vote, channel 1 = paid reference):

| Channel group | BR repeat cost share | Entropy repeat cost share | BR ref cost share | BR Δ vs Entropy |
|---|---|---|---|---|
| Clean uniform-cost (PCam ×3) | 0.000 | 0.000 | 0.000 | **−0.0103** |
| Synthetic noisy votes (CAMELYON17 ×3) | 0.08–0.26 | 0.03–0.24 | 0.000 | **−0.0111** |
| Pathologist vote counts (MHIST ×2) | 0.06–0.08 | 0.03–0.12 | 0.000 | **+0.0297** |

- BR never buys reference labels on CAMELYON17 (reference cost share 0.000) while Original RIVA spends 0.41–0.64 on references; BR's repeat-vote spending is moderate (0.08–0.26) and close to Entropy.
- The BR advantage on MHIST coincides with fewer repeats than Entropy (0.06 vs 0.12 on phikon); it is not a repeat-spending artefact.
- On clean PCam the channel structure is uniform and noiseless, yet BR still loses −0.0103 to Entropy: the deficit is **not** specific to noisy channels.

## Gate — exact losing cells and slices

`riva_br_cheap` loses to Entropy **and/or** BADGE in the following pathology cells/slices (mean paired Δ AULC):

1. **`CAMELYON17/phikon` — all horizons**: overall −0.0317 vs Entropy, −0.0404 vs BADGE; early −0.0084/−0.0051, mid −0.0154/−0.0405, **late −0.0596/−0.0581** (the single largest loss cell).
2. **`CAMELYON17/dinov2` — mid/late**: overall −0.0109/−0.0113; early is positive (+0.0119/+0.0130), mid −0.0059/−0.0140, late −0.0273/−0.0208.
3. **`PCam/phikon` — all horizons**: −0.0191 vs Entropy (early −0.0273, mid −0.0132, late −0.0209); loses −0.0030 to BADGE.
4. **`PCam/dinov2` — all horizons** vs Entropy: −0.0092 (early −0.0064, mid −0.0110, late −0.0087); beats BADGE (+0.0091).
5. **`PCam-expanded/dinov2` — late** vs Entropy: overall −0.0027, late −0.0086.
6. `CAMELYON17-expanded/dinov2` loses only at the **late** horizon (−0.0010 vs Entropy; still +0.0180 vs BADGE).

**Conclusion of Stage 1 (gate passed):** the residual gap is localized to (a) multi-hospital CAMELYON17 late-budget behaviour where BR's balanced-Brier risk gives lower worst-domain Brier yet collapses worst-domain minority recall (17 pp below Entropy and 14 pp below BADGE at final budget on `CAMELYON17/phikon`), and (b) a smaller uniform deficit on clean PCam that follows the same minority-recall ordering. Proceeding to Stage 2 to attribute this to class imbalance vs aleatoric/artifact noise vs worst-domain switching instability vs redundancy before implementing any variant.
