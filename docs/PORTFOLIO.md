# Applied scientist case study

## RIVA AI · Budgeted annotation under distribution shift

The project extends the DAPA question of where to spend a limited annotation budget for heterogeneous deployments. It compares established random, uncertainty and expected-error-reduction policies while charging for labels used only to score acquisitions. This exposes the trade-off between buying better ranking evidence and buying more training examples.

The experimental implementation uses frozen ResNet-50 features, exact counterfactual refits, role-separated annotation replay, and artifact-derived risk curves. OfficeHome supplies 15,588 images across four image domains. The official CAMELYON17 training subset supplies 3,328 patches grouped into 26 patients across three hospitals. The workbench shows measured development outcomes, purchases eligible labels, refits the loaded model and exports a cost report. [Findings](EXPERIMENTAL_FINDINGS.md) · [Workbench](../README.md)

## Resume bullets

- Implemented reproducible, matched-budget active-learning studies on OfficeHome and a 3,328-patch, 26-patient CAMELYON17-WILDS development subset, tracking labels used for training and acquisition scoring separately.
- Implemented matrix-free conjugate gradient for multinomial Newton updates. At 96 projected features, the reproduced four-candidate benchmark took 3.84 seconds and 348 MiB peak process RSS versus 17.47 seconds and 941 MiB for the dense solver, with branch weights agreeing within `2.5e-10`. [Measured configuration](evidence/development_reproduction_2026_12_09.json)
- Built a FastAPI, React and SQLite research workbench linking trained models, budgeted annotation replay, measured domain risk and exportable experiment reports. Verified the end-to-end workflow in Chromium.

## Interview walkthrough

1. Explain EER as an expectation of outcome-specific terminal losses and show why moving the maximum outside that expectation can reverse a ranking.
2. Show the same random or entropy learning curve at equal training labels and at equal total spend. The difference measures the opportunity cost of reserving units for scoring on the recorded histories.
3. Derive the Hessian-vector product from the softmax class covariance. Discuss when matrix-free iteration loses to dense factorization and compare runtime and peak RSS at each measured width.
4. Explain why errors are averaged within patient before hospital aggregation and why stochastic seeds measure algorithm variability. Discuss the two-patient outcome groups and the five-patient NuCLS limit.
5. In the workbench, run one purchase each under random and entropy starting from the same archived model. Compare the new domain losses and download the reports that record the transactions.

[Verified demonstration script](../portfolio/DEMO_SCRIPT.md) · [Contribution and evidence register](MAJOR_RESEARCH_CONTRIBUTIONS.md)
