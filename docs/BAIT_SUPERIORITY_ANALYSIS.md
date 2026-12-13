# BAIT comparison and the pool effect

The reference selector was previously matched against the authors' pinned GPU implementation on all six numerical cases. This follow-up uses the same forward expansion to twice the batch size and backward pruning to the target size, with BAIT's eligible-population mean Fisher construction. It shares the frozen binary head and uses observed-channel Fisher factors. That is a faithful selector reproduction in a shared-head noisy-channel adaptation. [BAIT paper](https://arxiv.org/abs/2106.09675) · [Selector verification](CANONICAL_BAIT_REPRODUCTION.md)

| Cell | RIVA minus BAIT area | Positive histories out of five |
| --- | ---: | ---: |
| A | −.02757 | 0 |
| B | +.01052 | 4 |
| C | −.02349 | 0 |
| D | +.01076 | 3 |

Expanded scoring increases RIVA's lead over BAIT by just +.00024 with the expanded candidate inventory. BAIT's area drops from .72250 to .69021 when the eligible pool changes, with four of five seed effects negative. Its population Fisher target and the offered candidates both change in that comparison. Scoring-invariance controls confirm that BAIT does not consume the added scoring features. The earlier positive expanded result shares this directional lead, but the controlled experiment finds little effect from adding scoring features to an already expanded pool. Two outcome patients per hospital preclude an informative grouped interval. [Paired effects](evidence/information_quality/report.json)
