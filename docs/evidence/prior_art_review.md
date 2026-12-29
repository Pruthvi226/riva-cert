# Prior art review (Phase 3)

This review relies on the verified locator tables in
`docs/RELATED_WORK_MATRIX.md` and `docs/NOVELTY_MATRIX.md` (previously checked
against publisher pages and preprints). Links below are the identifiers recorded
there.

## Closest methodological neighbours

1. **Expected Error Reduction.** Roy and McCallum (ICML 2001) and Mussmann et al.
   (*Active Learning with Expected Error Reduction*, arXiv:2211.09283, §6)
   model the expected reduction of a terminal validation loss after one query.
   Generalized EER allows the terminal loss to be a robust group risk. RIVA-BR
   is a generalized-EER instance whose terminal loss is the worst-domain
   class-balanced Brier risk under a Laplace approximation of a noisy-channel
   logistic head; it does not claim EER itself as novel.
2. **Domain-wise / distributionally robust acquisition.** He et al. (ICML 2024,
   PMLR v235, Eqs. 4-7) target source-domain mixture mismatch; Takeno et al.
   (ICML 2025, §4) use worst-distribution GP posterior variance; Jakeman et al.
   (2026 preprint, Eqs. 11-13) formalize risk-aware goal-oriented Bayesian
   experimental design with worst-target aggregation as a limiting case.
   RIVA-BR's worst-domain aggregation has strong precedent; its distinction is
   the combination with noisy annotator channels, shared posterior updates and
   paid reference queries.
3. **Noisy-label and repeat acquisition.** Lin et al. (AAAI 2016) establish
   re-active learning with relabeling; Yan et al. (AISTATS 2012, Eqs. 6-9)
   select item-annotator pairs; Matsuo et al. (CVPR 2025) allocate supervision
   levels by value-to-cost ratio. RIVA-BR models both cheap noisy votes and
   costlier reference labels in one likelihood and uses a cost-normalized
   selection key; Phase 3 additionally tests a cheap-channel gating restriction.
4. **Uncertainty and diversity baselines.** BALD (Houlsby et al., 2011),
   BatchBALD (Kirsch et al., 2019), BADGE (Ash et al., ICLR 2020), Core-Set
   (Sener and Savarese, ICLR 2018), BAIT (Ash et al., NeurIPS 2021) and EPIG
   (Bickford Smith et al., AISTATS 2023) are the matched-protocol comparators;
   they are implemented and run on the same splits and budgets rather than
   compared to published numbers.

## Pathology-specific context

Mussmann et al. (2022, Tables 3 and 5) report shifted CAMELYON17 results with
VGG16 and a different label budget/validation protocol (entropy 97.62 ± 0.10,
BADGE 97.67 ± 0.17, MELL 96.59 ± 0.60 mean normalized accuracy curve area over
ten trials). Those numbers are not numerically comparable to the frozen-feature,
matched-budget RIVA replay here and are cited only as context.

## Novelty and priority statement

The repository's prior novelty audit (`docs/NOVELTY_VERIFICATION.md` and
`docs/NOVELTY_MATRIX.md`) records equation-level comparisons for the original
RIVA-JOINT criterion. Phase 3's contribution is an incremental, independently
specified extension: posterior-integrated class-balanced worst-domain risk
reduction (RIVA-BR) with two-stage candidate screening and an explicit
cheap-channel cost gating variant. No priority claim is made over generalized
EER, robust Bayesian experimental design, or item-annotator active learning;
Phase 3's test is empirical: whether this combination beats the strong
matched-protocol baselines on the locked pathology benchmark.
