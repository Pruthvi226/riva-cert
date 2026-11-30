# Measured data quality

The corrected NuCLS single-rater Kaggle mirror contains 59,485 nucleus records in 1,744 FOVs, 124 identified patients/slides and 18 tissue-source sites. RGBs and masks decoded successfully. There were zero duplicate RGB SHA-256 groups across distinct FOVs and 12 original split files. There were 977 FOVs with different RGB and mask dimensions, 111 non-positive-area boxes and 776 out-of-bounds boxes. 58,598 records pass both crop geometry predicates. Original geometry is retained and flagged.

The proposed three-way mapping uses the author superclasses tumor_any, nonTIL_stromal and sTIL, yielding 21,296, 10,486 and 19,192 records before geometry screening. The 7,911 ambiguous and 600 other-nucleus labels are outside the mapping. Counts are inventory totals and have not been used for model tuning.

The author P-truth CSV contains 1,358 unique nucleus anchors, 54 FOVs and 38 rater columns. Populated cells can contain status values, so the non-null count alone does not establish replayable votes. The five identified patients in the anchor table all occur in the single-rater mirror. Treat them as linked when partitioning.

Machine-readable reports are under artifacts/data_manifests/.

OfficeHome decoded 15,588 images across 65 categories and four domains. There were 2,427 Art, 4,365 Clipart, 4,439 Product and 4,357 Real World images. There are 398 duplicate SHA-256 groups, including 9 spanning domains. Planner paths use opaque identifiers. The label table covers the same unique sample IDs.
