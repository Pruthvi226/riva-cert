# Predictable acquisition headroom

The archived 48 opening menus contain 768 eligible actions and 1,536 exact hypothetical refits. Each 16-action menu supplies the realized gain from the replayed response and the expected gain obtained by weighting both response branches under the fitted response model. Gains use the change in worst-domain balanced accuracy on the original grouped development outcome roles.

The realized oracle chooses after seeing responses and outcome labels. The expected oracle uses outcome labels to score each hypothetical branch, then weights by the opening response model. Its maximum bounds only the response-weighted objective on that particular menu. The table fixes one published comparator adaptation per cohort and archive, selected retrospectively by largest mean realized gain. Random is the exact uniform average across the menu. A meaningful menu requires expected oracle gain of at least .005 and an expected lead of at least .005 over the fixed comparator. Ranks use Spearman with ties and omit constant menus. All 48 rows include the expected and realized gains of both RIVA variants, the comparator, random and both oracles. [Opening results](evidence/pair_complementarity/singleton_openings.csv) · [Archive hashes](evidence/refit_approximation/verdict.json)

| Archive | Cohort | Strongest comparator | Best realized | Best expected | Comparator realized | RIVA legacy realized | Balanced RIVA realized | Random realized | Mean expected–realized ρ | Meaningful |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Refit | CAMELYON17 | EPIG | .01095 | .00360 | .00451 | .00168 | .00168 | −.00641 | −.250 | 1/8 |
| Refit | MIDOG25 | BAIT | .00807 | .00396 | .00423 | .00382 | .00570 | −.00165 | .521 | 1/8 |
| Refit | CIFAR-10N | MEZL | .01136 | .00078 | .01052 | .00907 | .00783 | .00075 | .005 | 0/8 |
| Refit | OfficeHome | Entropy | .00000 | .00000 | .00000 | .00000 | .00000 | .00000 | Undefined | 0/8 |
| Margin | CAMELYON17 | Entropy | .03972 | .00901 | .02793 | .02793 | −.00403 | .00842 | .520 | 1/4 |
| Margin | MIDOG25 | EPIG | .05502 | .02157 | .04457 | −.00412 | −.00121 | .00045 | .645 | 3/4 |
| Margin | CIFAR-10N | Weighted EPIG | .00751 | .00104 | .00564 | −.00034 | −.00067 | .00009 | −.117 | 0/4 |
| Margin | OfficeHome | Entropy | .00000 | .00000 | .00000 | .00000 | .00000 | .00000 | Undefined | 0/4 |

Six menus met both cutoffs, four in MIDOG and two in simulated CAMELYON17. All archived OfficeHome first-vote choices tied. The second MIDOG archive has the clearest conditional opportunity, but its expected oracle uses withheld outcomes. The later matched pair diagnostic checks whether the existing surrogate can recover useful choices without those labels. The compressed singleton checkpoints contain only aggregate diagnostic scores and menu hashes. [Pair outcomes](PREDICTIVE_COMPLEMENTARITY.md) · [Headroom and paired-effects figure](evidence/pair_complementarity/headroom_and_pair_effects.pdf)
