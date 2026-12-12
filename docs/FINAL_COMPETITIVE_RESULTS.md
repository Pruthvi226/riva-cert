# Competitive benchmark verdict

Two focused development iterations tested matched solvers, a common batched projection kernel and a constructed switching fixture. The initial objective cross-check caught inconsistent whitening. Verified runs use the repository transform and include a direct-inversion regression test.

**Mathematical contribution.** Domain exchange and tangent outer approximation use standard arguments. Reusing Woodbury inverses and domain scores changes computation without adding a bound. The prior posterior rank/support theorem remains the strongest scoped mathematical result.

**Computation.** Ordinary exchange closed the real 30,000-batch catalogs in one pass and achieved up to 5.05× over vectorized exhaustive scoring. Caching added overhead on these catalogs. In the 24-domain stress case, caching was 7.66× faster than ordinary exchange and 1.34× faster than exhaustive evaluation. The complete lane agreed with compatible published-style exact-design formulations where they certified. Boscia and Bayesian c-optimal screening remain literature comparisons.

**Prediction.** At 18 votes, 64-candidate information achieved mean worst-domain Brier 0.49307 on simulated CAMELYON17. Four-candidate information gave 0.52342 and the best four-candidate external scores gave 0.51412. The wider policy also had the best descriptive Brier under the joint caps in that simulator. MIDOG gave 0.19348 for the wider search and 0.19352 for ActiveLab. Both paired adjusted intervals included zero. Under the CPU cap, the wider MIDOG policy averaged four votes and trailed the best measured comparator. Different menu widths make the wide comparison an intervention on search breadth.

**Label expenditure.** The wider policy reached the CAMELYON17 Brier target once at nine votes. The controls did not reach it through 18. No method reached the balanced-accuracy target. Two MIDOG openings already met the Brier target. The wider policy required 16 votes on its one additional paired hit against ActiveLab or entropy, which took 13. The evidence does not establish general savings or predictive superiority on recorded expert responses. The outer evaluation remains locked.

[Optimization](EXTERNAL_OPTIMALITY_BENCHMARK.md) · [Prediction and cost](ANNOTATION_EFFICIENCY_RESULTS.md) · [Prior art](SCIENTIFIC_PRIORITY_REVIEW.md)

## Equal-resource validation

**Mathematical superiority was not established.** The competitive extension is established integer-hull branch-and-bound and domain exchange applied to a common posterior objective. The strongest scoped original contribution remains the sharp posterior rank/support and arbitrary-cap result. The full-width fitted audits recovered no extra rank-specific deletions and incurred proof overhead. [Priority review](SCIENTIFIC_PRIORITY_REVIEW.md) · [Rank audit](RANK_BOUNDARY_PRACTICAL_VALIDATION.md)

**Computational superiority is workload-dependent.** The same-objective Frank–Wolfe comparator certified all 32 primary cases and took 3.06 ms at the 64-action median, versus 10.96 ms for RIVA tangent branch-and-bound. The inverse-information MILP timed out 25 times. This result and the earlier sampled-catalog advantage both belong in the record. [Complete inventories](COMPLETE_INVENTORY_OPTIMIZATION.md)

**Predictive superiority is unestablished.** Under shared access through width 192, some simulator and recorded-vote development results favor RIVA, while EPIG led the 64-candidate CIFAR-10N comparison and fast controls matched or beat RIVA in several CPU regimes. The pathology balanced-accuracy bottleneck remains. The supervisor-controlled outer evaluation was not opened. [Candidate access](EQUAL_CANDIDATE_ACCESS_RESULTS.md) · [CPU caps](EQUAL_COMPUTATION_RESULTS.md) · [Minority diagnostic](MINORITY_CLASS_DIAGNOSTIC.md)

## Predictive bottleneck cycle

**Mathematics.** The strongest scoped claim remains the sharp posterior rank/support and arbitrary-cap characterization. The additional fitted rank audits produced no rank-only deletions beyond convex-mixture screening. Pretrained encoders, class reweighting, attention pooling and Frank–Wolfe have established precedents. [Scientific priority review](SCIENTIFIC_PRIORITY_REVIEW.md) · [Representation sources](REPRESENTATION_BENCHMARK.md)

**Computation.** On the new 48-action full fitted geometries, the optional Frank–Wolfe backend certified ten of 12 opening problems, and median complete time was 409 ms versus 209 ms for exact branch-and-bound. Earlier low-dimensional complete-inventory speed advantages remain valid for the corresponding conditions. Expensive screening stays opt-in. [Backend timings](FRANK_WOLFE_BACKEND.md)

**Prediction.** Full development supervision and wider ResNet-50 features exposed useful discrimination on CAMELYON17, CIFAR-10N and OfficeHome. MIDOG's matched DINOv2 experiment did not solve its worst-domain discrimination bottleneck. The shared model improvements benefited competing policies too. At equal annotations, RIVA led MIDOG descriptively on worst Brier and BA. The target remained unreached and RIVA completed zero or one update under the one-second post-opening CPU budget. The cycle establishes no predictive superiority or label savings. [Headroom](PREDICTIVE_HEADROOM_ANALYSIS.md) · [Matched acquisition](STRONG_MODEL_ACQUISITION_RESULTS.md)

## Closure comparison with larger paid openings

All policies shared the same fixed predictor, observations, calibration references and candidate menus in each 64- or 256-opening arm. With 256 opening votes, the strongest controls were BADGE and ActiveLab in simulated CAMELYON17, BEMPS in recorded MIDOG and entropy in CIFAR-10N. OfficeHome tied. Scope remains development-only. [Measured results and paid costs](EXPANDED_DEVELOPMENT_SUPERVISION.md)
