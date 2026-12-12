# Historical DAPA planner recovery

The adjacent legacy `research_project` tree contains the planner, its candidate generator, the greedy budget optimizer, historical ablation CSVs and a final-results report. The legacy Git checkout has an unborn branch and untracked files. The files establish that an implementation exists and can be inspected. Its exact historical execution revision remains unknown.

The default additive score is `clip(0.40 × deployment_need + 0.40 × uncertainty + 0.20 × fidelity_reliability, 0, 1)`. Default low, medium and high reliability assumptions are 0.80, 0.92 and 1.00. Candidate-generation default costs are 1, 3 and 10. The value/cost strategy divides the value by `max(cost, 0.1)`; the budget optimizer greedily accepts affordable actions and caps selection at one fidelity per sample. Run-specific overrides are possible. The simulated costs and fidelity assumptions require separate justification before transferring DAPA to a matched RIVA comparison.

| Legacy file | SHA-256 |
|---|---|
| `planner/value_estimation.py` | `3cFF56C229F15160F97E2CD701D2B14ED1EDC67D492DB48782A8309BBF5A0AFF` |
| `planner/candidate_generation.py` | `10B64B7ACCADF34CEA7B3D0DFF33DEE0EB9D0C4E74EAA27CFA4D5A6551A8D43D` |
| `planner/budget_optimizer.py` | `93E41EB184903A4D388D2C324E248AC042813DCB3889DAAEEC816FF6D5062A2C` |
| `results/ablation_results.csv` | `37F79078541EEC05C8C655949D0ED0BE6AAF8AC278D449E5D4DD26315DDB0936` |

The 20% budget rows in the recovered CSV reproduce the published means across three recorded seeds when averaged and rounded to two decimals.

| Historical condition | Mean accuracy |
|---|---:|
| Full DAPA | 60.62% |
| Without deployment need | 61.71% |
| Without cost awareness | 63.19% |

These are historical aggregates. Several local scripts write the same ablation filename, and the file lacks a run manifest linking it to a specific source snapshot, predictions and splits. A fair matched-budget rerun would require the same initial state, observed annotation channels, outcome groups and representation as the RIVA development comparator. The original planner and research tree were preserved in place.
