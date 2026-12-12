# Phase 0 reviewer decision package

**Decision pending.** The user authorized development within the existing gates and asked for this review. No independent reviewer decision or supervisor approval has been recorded. The working recommendation is to treat the fixed-information objective as established goal-oriented design and review only a narrower computational and empirical hypothesis. [Decision log](DECISION_LOG.md) · [Research protocol](RESEARCH_PROTOCOL.md)

## Hypothesis

At the same simulated annotation and compute budgets, screening calibration partners by shared uncertainty can preserve the best two-action information reduction while scoring fewer pairs. In the restricted rank-one case, the exact partner maximizes squared covariance coupling divided by its normalization. For the general case, scoring and pruning require separate error analysis. Predictive utility is a second hypothesis. A cost-matched replay must show whether the saved compute or better pairing improves actual post-update patient-grouped Brier. [Derivation](MATHEMATICAL_DISTINCTIONS.md) · [Closest work](RELATED_WORK_MATRIX.md)

## Data and identifiability

| Evidence | Implication for a pilot |
|---|---|
| The CAMELYON17 reproduction already covers all 26 patients and 30 slides allowed by the official training-role restriction in the three development hospitals. It has two outcome patients per hospital. | More patches from those slides increase within-patient coverage. A controlled channel simulation can test mechanisms on this release. Independent real-rater and unseen-hospital claims require different evidence. |
| CrowdGleason provides aligned trainee-vote columns on 13,824 training and 2,327 validation patches. The training vote-overlap graph includes all 21 rater pairs. Neither development CSV contains a trusted reference column. | Replay can use only observed trainee slots under a declared availability model. Reported expert consensus is in the curated test set. An independent development reference, class-aligned identifiable model, or a separately named simulation is needed for a calibration purchase. |
| CIFAR-10N provides aligned human votes and author-reference training labels. The author also provides batch-level worker metadata. | Possible supplementary reference-label replay following correspondence and assignment checks. The submitted-vote positions alone do not identify permanent annotator channels or a natural domain-shift benchmark. |
| MIDOG++ publishes detection and adjudication outputs in its JSON and SQLite distributions. License and availability are recorded for the metadata; full images exceed current capacity. | A specimen-grouped detection comparison could complement the classification study after review. Independent repeat-label replay needs the corresponding rater-level response data. |

The CrowdGleason audit opened only train and validation members of the checksum-verified deposit. Co-observation is evidence of overlap. It leaves missingness, conditional independence, class correspondence, confusion-matrix rank, and independent audit separation to be established. Preserve the curated test role. [Dataset registry](DATASET_REGISTRY.md)

## Comparators and falsification

- Compare pair search to exhaustive subsets and cost-matched greedy, two-step look-ahead, and forward/backward goal-oriented design using identical candidate and response information. Measure objective error, exact-pair recall, and compute separately. In the zero-coupling control the predicted interaction must vanish. A candidate that loses the exhaustive optimum under its exact stated assumptions fails the mathematical check.
- Compare downstream acquisition to shortlist entropy, full-pool entropy, random, fixed calibration allocation, and a multi-rater comparator where repeat annotations are eligible. Use matched initial evidence, annotator access, costs, model, and patient-grouped outcome roles. Use no purchased scoring set in the proposed arm and let other arms spend their unused units on labels. Separate the real-vote replay and controlled noise conditions.
- Retain all seeds and spec failures. Drop a broad accuracy claim if a favorable local surrogate change does not reliably track paired realized predictive improvement. A runtime claim requires comparable solver settings and results within a prespecified tolerance. Confirmatory practical effect thresholds remain draft until the development comparison and review.

The proposed bounds for an approved first pass are two CPU-hours for a fixed-matrix exhaustive comparison, eight CPU-hours for an existing-cache simulated-channel development pilot, and one optional pathology replay iteration with a four GPU-hour extraction limit after verified development references and capacity are available. Each iteration requires its precursor to meet the stated falsification checks. These are reviewable caps for the requested three-iteration limit. [Existing measurements](EXPERIMENTAL_FINDINGS.md) · [Outer evaluation lock](PROTOCOL_LOCK.md)

## Current hypothesis ledger

| Candidate | Evidence to date | Review status |
|---|---|---|
| A worst-domain trace-inverse criterion with nuisance adjustment constitutes the main novelty | Single-target equivalence to goal-oriented design and a 2026 risk-aware predictive design precedent | Broad novelty claim withdrawn. |
| Shared nuisance directions make some pairs complementary | Completed algebra checks show positive, negative and zero worst-domain effects in fixed designs | Analytically supported in stated cases. Priority and annotation benefit unestablished. |
| Structured calibration partner screening improves compute at retained acquisition quality | Exact ordering derived for zero-value rank-one calibration actions. General case remains open. | Proposed as the narrower methods question. |
| Paid adaptive scoring earns back its label cost | Existing paid EER underperformed simple controls. Prior shared-budget policy selection is established. | Keep as a distinct empirical question. |

The 9 December search covered rank-one interaction in goal-oriented design, nonmyopic and batch active learning, group-robust predictive design, and joint routing and calibration under heterogeneous label costs. [Related-work matrix](RELATED_WORK_MATRIX.md)
# Domain-screening comparison for the independent holdout

For equality of the optimization problem, map the prior precision, each rank-one information contribution, each domain factor, and the feasible partner set onto a common instance. Require equality of every candidate's residual objective up to a candidate-independent positive affine transform. For equality of the screening mechanism, also require the same candidate-specific lower-bound function or the same rejection predicate for every feasible incumbent. Matching a minimizer on one instance is insufficient.

| Primary source | Objective and feasible set | Screening equivalence |
|---|---|---|
| Attia, Alexanderian and Saibaba, §3.1 Eq. (11) | Write their posterior precision as the prior precision plus the two rank-one contributions and set the goal map to one domain factor. The projected covariance trace then equals one RIVA-CPS domain residual, including a nonzero direct calibration projection. Tracing a stacked goal map sums domain traces, whereas RIVA-CPS uses their maximum. The main optimization uses relaxed sensor weights. | The projected trace is established. Their low-output-dimensional solves and gradient optimization do not establish the same discrete, heterogeneous-cost rejection predicate. [Primary paper](https://arxiv.org/pdf/1802.06517) |
| Jakeman et al., §§2–3 | Their nested risk can use worst-case aggregation across goals. A discrete grouped target with constant linear-Gaussian posterior uncertainty is closely related at the objective level. Their implementation differentiates over simplex weights. | The reviewed sections do not derive a Cauchy bound followed by an exact-subset domain residual for a fixed two-action affordable search. [Primary paper](https://arxiv.org/html/2609.08023v1) |
| Lakemond et al., §3 | The nearest-neighbour predicate uses the sum of evaluated nonnegative squared distance coordinates. The RIVA-CPS predicate uses the maximum of evaluated goal-specific posterior traces. Both form a monotone lower bound. For two evaluated coordinates or domains with values 2 and 2 and threshold 3, the partial sum rejects and the partial maximum keeps the candidate. | The general partial-evaluation strategy is established prior art. The rejection predicates and objectives differ. [Primary paper](https://pdfs.semanticscholar.org/a446/bd80ec3062821505d19cf51fc518b5b9012c.pdf) |

The measured contribution is the implementation and evaluation of combined bounds for fixed-precision, heterogeneous-cost rank-one partner selection. The subset-maximum argument applies to exact per-domain scores of other ranks, but rank-k implementation, comparable end-to-end complexity, and priority of the combination remain unverified. [Screening proof](CPS_RELEASE_METHOD.md) · [Independent holdout](CPS_RELEASE_RESULTS.md)
