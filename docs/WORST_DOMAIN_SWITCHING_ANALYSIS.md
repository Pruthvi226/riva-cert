# Worst-domain switching after the observed response

For an action with response masses \(z_r\), write \(R_{rd}\) for resulting loss in domain \(d\). Two different policies follow from

\[
\mathbb E_r\max_d R_{rd}=\sum_r z_r\max_d R_{rd}
\quad\ge\quad
\max_d\sum_r z_rR_{rd}=\max_d\mathbb E_r R_{rd}.
\]

The left side lets the highest-loss domain depend on the response. The right side chooses one domain before averaging. Equality holds when a domain maximizes every positive-mass branch, including ties. With fixed prevalence and unchanged decisions, the right side equals the opening worst loss. The left side can still be larger. For two equally likely branches with domain risk vectors \((.10,.40)\) and \((.40,.10)\), the opening and maximum-of-expected risks equal .25. The expected maximum is .40. The score gap is .15 for a unit-cost vote. The test constructs those vectors explicitly from valid target probabilities and unchanged threshold decisions.

The largest measured fixed-risk switching penalties across eight openings per cohort were .01025 in CAMELYON17, .02080 in MIDOG, .00485 in OfficeHome and zero in the single-domain CIFAR-10N task. In new MIDOG openings, changing from expected maximum to maximum of expected fixed risk reduced realized regret from .02107 to .02003 and expected-refit regret from .01109 to .00936. Both variants still had materially higher realized regret than the strongest matched comparator. Thus the choice of aggregation mattered in this diagnostic, while changing its order did not rescue predictive performance. [Opening-level comparison](evidence/fixed_reference/paired_results.csv)
