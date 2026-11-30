# Experimental plan and preregistration template

Status: draft; freeze values after development-only pilot. No measured results yet.

| ID | Question | Comparison | Evidence / gate |
|---|---|---|---|
| T01 | Does outcome ordering matter? | max-after-outcome vs max-of-mean | exact two-domain ranking reversal |
| T02 | Does first-order gain cancel? | expected gradient vs exact refit | analytic and numerical identity under matching model |
| T03 | Is certificate calibrated? | Hoeffding intervals, point and bootstrap | Monte Carlo coverage with fixed models and independent clusters; adaptive reuse negative control |
| T04 | Is channel uncertainty material? | known/estimated/misspecified T | simulated known truth and multi-rater replay |
| T05 | Is look-ahead scalable? | exact refit vs Newton/CG vs one-step | ranking, sign error, regret, wall time, memory |
| E01 | Does RIVA improve robustness? | all matched-budget baselines | paired worst-domain AUBC, mean AUBC, per-domain curves |
| E02 | Which mechanism contributes? | switch/risk/cert/channel/requery ablations | effect and uncertainty, equal budget |
| E03 | Does it generalize? | WILDS + NuCLS + external vision | dataset-specific metrics and consistent directional effect |
| E04 | Is it robust to failures? | varied costs/noise/shift/audit size | curves, stopping and coverage, failure modes |
| E05 | Does it remain practical? | shared shortlist, compute-matched methods | time per query, total runtime, GPU/CPU memory |

## Lock before opening test labels

- Dataset versions, metadata hashes, patient/slide/group unit, split hashes; official WILDS vs custom LOHO named separately.
- Initial training/audit/calibration labels and costs. Seed list: propose 42–51 CAMELYON17; 42–46 other datasets, adjust only on pilot rationale before lock. Report all.
- Proposed normalized incremental budgets 0, 0.02, 0.05, 0.10, 0.20 of defined clean-label pool reference cost; ensure feasibility per channel; report absolute units and budget grid. Do not equate percentage of cost with percentage of labeled items. Synthetic costs e.g. 1/2/5 units, justified only as scenarios; equal-cost control.
- Primary endpoint: worst-domain balanced-accuracy AUBC (across outer folds) with fixed common cost grid; primary comparator closest robust EER; secondary random, domain-wise, ActiveLab and others. Official WILDS accuracy separate. Lock direction, practical effect and confidence interval procedure after pilot. Do not choose by outer test.
- Candidate lambda, damping, channel uncertainty radius, shortlist and calibration rules; identical development tuning effort; document all final values and why. Fresh audit shards must have adequate cluster sizes; if not, downgrade claim or redesign.
- Paired oracle draws via stable per-item/channel/repeat seeds; deterministic tie break. Never infer hidden labels for initial selection or quotas.
- Primary contrast and Holm-adjusted secondary contrasts; report patient/slide bootstrap conditional on observed sites, seed spread separately; five sites do not support sweeping claims about all hospitals. Predefine missing/undefined metrics, incomplete runs, and stop-policy evaluation.

## Required artifact format

`runs/<run_id>/config.yaml`, `manifest.json`, `budget.csv`, `acquisitions.parquet`, `predictions.parquet` (restricted test evaluator), `metrics.json`, `runtime.json`, `stdout.log`, `status.json`. Record actual values only. Acquisition log contains action, cost, score, uncertainty interval, pre/post worst domain (predicted), selected channel, observed label, and cumulative cost. Do not log hidden oracle labels into the planner. Aggregate script generates main table, budget curves, domain heatmap, coverage vs audit size, exact vs approximate scatter, runtime plot, ablation and stress panels. Every figure/table records run IDs. No manually entered paper results.

## Go/no-go decision

Proceed to manuscript only if the closest-method comparison supports a genuinely distinct mechanism or a compelling rigorously documented negative finding. If lower bounds are consistently vacuous, report that and consider an empirical uncertainty policy without certification claims. If the new method underperforms random or strong EER, debug on development only, then report the locked results. Do not select only favorable datasets/seeds/budgets. Any post-lock method revision is a new exploratory version requiring a new independent confirmatory plan.
