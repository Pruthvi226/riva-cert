# Controlled pool and scoring expansion

All cells use the same original-pool PCA transform, 512 opening first votes, four calibration tuples, six paid scoring references, threshold and outcome patients. First responses are simulated and paired on overlapping items. At each round, every policy in a cell receives the same 80 eligible candidates. The same random priority order is projected into the original and expanded pools. This holds menu width fixed while letting the inventories admit different observations. Each history pays 536 units at opening and 600 after sixteen joint batches. Unlabelled scoring patches add no label charge. [Frozen design](INFORMATION_QUALITY_PROTOCOL.md) · [Learning curves](evidence/information_quality/factorial_learning_curves.pdf)

| Policy | A original pool and scoring | B expanded pool, original scoring | C original pool, expanded scoring | D expanded pool and scoring |
| --- | ---: | ---: | ---: | ---: |
| Joint RIVA | .69493 | .70073 | .69902 | .70097 |
| Greedy minimax | .69493 | .70073 | .69902 | .70097 |
| BAIT | .72250 | .69021 | .72250 | .69021 |
| Mean Fisher | .69849 | .70963 | .70230 | .70785 |
| Mean with identical RIVA targets | .69907 | .70352 | .70260 | .71058 |
| Batch EPIG | .67953 | .69479 | .69258 | .70386 |
| BADGE | .69067 | .69319 | .69067 | .69319 |
| BEMPS | .68516 | .70882 | .68734 | .71530 |
| ActiveLab | .71544 | .69144 | .71544 | .69144 |
| Entropy | .71323 | .69570 | .71323 | .69570 |
| Random | .65352 | .68379 | .65352 | .68379 |

The table reports normalized worst-hospital balanced-accuracy area over 0–64 additional votes. The joint RIVA pool effect is +.00580 given original scoring and +.00195 given expanded scoring. The scoring effect is +.00408 given the original pool and +.00024 given the expanded pool. The interaction is −.00384. The main effects average +.00387 for pool and +.00216 for scoring. Joint RIVA and greedy minimax give the same observed curves in all four cells.

RIVA's A-to-D gain is +.00604 on a common opening. BAIT drops by .03230 when the pool changes, with identical results within each pool across scoring conditions. On both expanded-pool cells, RIVA's lead over BAIT is primarily associated with BAIT's decline. The experiment holds the projection and opening fixed, and BAIT's eligible-population Fisher and menu composition both legitimately change with the pool. Consequently their separate effects on BAIT are unresolved. The much larger previous archival-to-expanded difference is not reproduced under these controls. That earlier comparison changed the projection, opening labels, scoring set, candidate identities and width together. [Per-seed effects and interactions](evidence/information_quality/factorial_effects.csv) · [Earlier scaling results](LONG_HORIZON_PREDICTIVE_RESULTS.md)

All 220 factorial histories complete, adding 14,080 first votes after opening. The four factorial jobs consume 509.08 process-CPU seconds including setup, audit evaluation and checkpoints. The cap and compute jobs consume another 145.03 seconds. Peak worker memory across those six jobs is 1,231,032 KiB. [Resource ledger](evidence/information_quality/report.json)
