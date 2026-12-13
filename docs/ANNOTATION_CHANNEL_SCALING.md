# Noisy-channel information and mixed-action costs

At the fixed 512-first-vote opening, a separate sensitivity analysis buys 4, 16, 32 or 64 repeat/reference tuples. The repeat costs one unit and the reference costs two. Calibration requests sample both recorded first-vote strata, and the realized reference classes can still be unbalanced. The scoring label purchases are held fixed within cohort and seed. These budgets isolate the effect of adding calibration evidence at its actual cost. They offer no equal-resource allocation comparison against buying more first votes.

| Noisy development lane | Mean worst-domain balanced accuracy at 4 / 16 / 32 / 64 tuples | Mean precision condition number at 4 / 64 |
| --- | --- | --- |
| CAMELYON17 archival | .6205 / .6251 / .6278 / .6536 | 14.70 / 21.53 |
| CAMELYON17 expanded | .7327 / .7531 / .7349 / .7562 | 28.14 / 34.97 |
| MIDOG25 | .5000 / .4611 / .4795 / .4821 | 23.83 / 60.13 |
| CIFAR-10N expanded | .9698 / .9722 / .9707 / .9687 | 21.33 / 43.76 |

Larger calibration samples sometimes move the fitted sensitivity and false-positive estimates substantially. The full estimate table includes reference support, repeat-channel rates and numerical precision conditioning. There is no monotone improvement across cohorts. CAMELYON17 uses simulator responses, and its policy estimates channel rates from paid evidence. MIDOG uses actual expert votes with panel-dependent references. CIFAR-10N uses recorded human votes and the benchmark training target as its reference.

At equal mixed-action cost four, both objectives choose from 24 first-vote, eight repeat and eight reference actions. Exact enumeration lets the count of actions vary with the tariff. In the first archival CAMELYON17 seed both robust and mean Fisher buy two repeats and one reference, and both achieve .71429. In the other seed, both buy three first votes and one repeat. RIVA then records .82990 versus .83505. On MIDOG both objectives finish at .50000 for both seeds despite different first-seed purchases. On expanded CIFAR the two RIVA runs buy four first votes, and the first mean-Fisher run buys two first votes and one reference. This separate probe is descriptive. [Calibration estimates](evidence/original_riva_scaling/calibration.csv) · [Mixed-action evidence](evidence/original_riva_scaling/report.json) · [Prior controlled allocation](CONTROLLED_ALLOCATION_RESULTS.md)
