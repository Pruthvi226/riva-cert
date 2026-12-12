# Domain aggregation under matched updates

Each exact, influence and Newton action uses the same class-cost losses under both responses. The mean averages domain loss. Expectation of the maximum lets the worst domain depend on each response. Maximum of the expected domain losses chooses one domain on the response-averaged vector. Convexity guarantees that the first maximum gives at least the second posterior loss. That relation does not order the realized outcomes of their selected votes. [Switching proof](WORST_DOMAIN_SWITCHING_ANALYSIS.md)

| Iteration 2, new openings | Newton hard mean regret | Newton hard expected max | Newton hard max expected | Newton smoothed mean | Newton smoothed expected max |
|---|---:|---:|---:|---:|---:|
| CAMELYON17 | .03983 | .04168 | .04168 | .00278 | .04168 |
| MIDOG 2025 | .06013 | .06186 | .05319 | .05468 | .05855 |
| CIFAR-10N | .00728 | .00728 | .00728 | .00785 | .00785 |
| OfficeHome | .00000 | .00000 | .00000 | .00000 | .00000 |

The smoothed mean had a favorable descriptive result on a simulated CAMELYON17 set with two outcome patients per hospital. The same rule had higher regret than the strongest measured controls on MIDOG. The result is exploratory and the preregistered worst-domain successor still failed. Equal aggregation in CIFAR-10N is a check of the single-domain implementation. The project has no evidence to justify adding a further robust aggregation parameter or combining these variants. [Paired outputs including exact refits](evidence/refit_approximation/paired_actions.csv)
