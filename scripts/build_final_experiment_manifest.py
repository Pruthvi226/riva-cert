"""Inventory released evidence while keeping each study's counting unit explicit."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess


ROOT = Path("docs/evidence")
OUTPUT = Path("docs/FINAL_EXPERIMENT_MANIFEST.json")
COHORTS = "CAMELYON17, MIDOG25, CIFAR-10N and OfficeHome as reported by cohort"
GROUPS = "Development patients, specimens or images reused across paired openings"
HEAD = "Regularized binary clean or noisy logistic prediction head"
RUN_FAMILIES = (
    ("final_release", "Can horizon depth and priced references reduce predictive risk?", COHORTS,
     "Archived frozen representations and logistic/MLP heads", "Measured purchased votes, repeats and references",
     "Information, Brier lookahead and adapted published methods", "Worst-domain Brier at 36 units",
     "Balanced accuracy, macro-F1, recall, AUROC and compute", "Two-step Brier missed the threshold", "Grouped and paired sensitivity",
     "FINAL_PREDICTIVE_EXPERIMENTS.md"),
    ("final_consolidation", "Separate paid scoring and calibration knowledge from annotation spend", "CAMELYON17 and MIDOG25",
     HEAD+" and verified frozen features", "Same annotation spend with blinded controls",
     "Information, risk and external adaptations", "Worst-domain Brier",
     "Normalized BA, recall, macro-F1 and time", "The scoring-use effects differed between the two cohorts", "Paired grouped conditional intervals",
     "CONTROLLED_ALLOCATION_RESULTS.md"),
    ("competitive_release", "Test matched robust design optimization and acquisition", COHORTS,
     HEAD+" with frozen features", "Matched priced replay and separate finite solver catalogs",
     "Domain exchange, exhaustive, inverse MILP and compatible acquisition adaptations", "Exact trace objective and replay risk",
     "Certification, preprocessing, latency and memory", "Conditional speed and predictive effects", "Workload summaries and paired outcomes",
     "COMPETITIVE_BENCHMARK_RESULTS.md"),
    ("equal_resource", "Remove differences in eligible actions and compare computational envelopes", COHORTS,
     HEAD+" with fitted catalog geometries", "Identical vote costs and explicit computation limits",
     "RIVA, published singleton adaptations and common-objective exact solvers", "Normalized worst BA and certified trace",
     "Brier, minority recall, CPU and gaps", "Mixed predictive results and workload-dependent solver timing", "Matched opening effects and measured solver time",
     "FINAL_COMPETITIVE_RESULTS.md"),
    ("predictive_headroom", "Test representation and minority-discrimination bottlenecks", COHORTS,
     "ResNet-50 native or projected, MIDOG DINOv2, archived Phikon bags, logistic and MLP",
     "Full diagnostic references or matched initial and additional paid first votes",
     "Logistic, balanced heads, MLP, common-head acquisition methods and solver controls", "Grouped worst balanced accuracy",
     "Recall, macro-F1, calibration, rank metrics and confusion", "Several cohorts benefited from representation; MIDOG remained weak",
     "Grouped conditional comparisons and reused development units", "REPRESENTATION_BENCHMARK.md"),
    ("balanced_factorial", "Separate balance from minimax under a shared predictor", COHORTS,
     HEAD+" with frozen selected representations", "Fixed initial evidence, equal paid first votes and common candidate menus",
     "Factorial mean/minimax targets, legacy RIVA and eight matched controls", "Normalized worst balanced-accuracy area",
     "Recall, specificity, macro-F1, Brier, AUPRC and compute", "No robust superiority or annotation savings",
     "Paired sampled-unit intervals where estimable", "CORRECTED_FACTORIAL_RESULTS.md"),
    ("decision_identification", "Can paid audit labels certify the preferred action under unknown noise?", "Synthetic channels and admitted development cohorts",
     "Frozen refits, inverse-channel coordinates and grouped outcomes", "Fixed-state matched audits",
     "Identified linear programs and audit-blind control", "Decision coverage and regret",
     "Decisiveness and changed decisions", "No certified optimal action on the replay", "Conditional coverage and paired audit checks",
     "DECISION_IDENTIFICATION_EXPERIMENTS.md"),
    ("decision_diagnostic", "Can direct Bayesian decision risk select better first votes?", COHORTS,
     HEAD+" with shared posterior predictive draws", "Fixed-state paid single-vote branches",
     "MEZL, information and entropy", "Acquisition Spearman and realized regret",
     "Runtime, recall and specificity", "Development gate failed", "Prespecified paired opening contrasts",
     "DECISION_ACQUISITION_RESULTS.md"),
    ("fixed_reference", "Do fixed class denominators correct acquisition decisions?", COHORTS,
     HEAD+" and checked frozen features", "Paid training/analyzed scoring with fixed states",
     "Posterior normalization, weighted EPIG and shared controls", "Acquisition rank and regret",
     "Worst-domain switching, Brier and CPU", "Corrected risk failed the original gate", "Paired openings, shared outcome units",
     "FIXED_REFERENCE_COMPETITIVE_RESULTS.md"),
    ("refit_approximation", "Are inaccurate refit predictions or hard margins the acquisition bottleneck?", COHORTS,
     HEAD+" under opening influence/Newton and explicit refits", "Two hypothetical responses and one actual vote per probe",
     "Influence, exact, Newton, smooth margins and previously adapted baselines", "Within-opening rank and top-action regret",
     "Probability error, threshold switches and timing", "High numerical fidelity with weak acquisition decisions",
     "Paired repeated openings, no independent site inference", "REFIT_APPROXIMATION_BENCHMARK.md"),
    ("pair_complementarity", "Can joint branch scoring identify useful complementary annotations?", COHORTS,
     HEAD+" with frozen representations", "Two votes, 16 candidates and shared joint posterior",
     "Newton, exact, batch adaptations and sequential entropy", "Worst-domain balanced-accuracy gain and regret",
     "Recall, specificity, macro-F1, Brier and timing", "No cohort passed the frozen gate",
     "Observed paired openings, CAMELYON17 partial", "PREDICTIVE_COMPLEMENTARITY.md"),
    ("expanded_supervision", "Does more paid training supervision reveal an advantage for existing RIVA?", COHORTS,
     HEAD+" with fixed ResNet-50 and MIDOG DINOv2 representations", "64 vs 256 nested opening first votes and 16 matched later votes",
     "RIVA, BAIT, BADGE, EPIG, BEMPS, ActiveLab, entropy and random", "Normalized worst balanced-accuracy area",
     "Brier, macro-F1, recall, AUPRC, paid target and timing", "See the measured cohort-level primary comparison",
     "Paired development-unit bootstrap with family adjustment", "EXPANDED_DEVELOPMENT_SUPERVISION.md"),
)


def paths():
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "docs/evidence", "configs", "docs/EXPERIMENT_LEDGER.csv"]).decode().split("\0")
    expanded = [str(p.as_posix()) for p in (ROOT/"expanded_supervision").iterdir() if p.is_file()]
    return sorted(set(filter(None, tracked)) | set(expanded) | {"configs/expanded_development_supervision.json"})


def csv_counts(filename, identity, cost_column=None):
    with (ROOT/filename).open(encoding="utf-8", newline="") as stream:
        by_run = {}
        for row in csv.DictReader(stream):
            key = tuple(row[name] for name in identity)
            cost = int(row[cost_column]) if cost_column else 0
            by_run[key] = max(cost, by_run.get(key, 0))
    return dict(count=len(by_run), **({"added_ledger_units": sum(by_run.values())} if cost_column else {}))


def main():
    files = {}
    for path in paths():
        source = Path(path)
        data = source.read_bytes()
        if source.suffix in {".json", ".csv", ".svg", ".md"}:
            data = data.replace(b"\r\n", b"\n")
        files[path] = dict(bytes=len(data), sha256=sha256(data).hexdigest())
    studies = []
    for id_, hypothesis, datasets, head, annotation, controls, primary, secondary, verdict, uncertainty, report in RUN_FAMILIES:
        studies.append(dict(study=id_, hypothesis=hypothesis, datasets=datasets, model_and_representation=head,
                            annotation_protocol=annotation, comparison_methods=controls, evaluation_units=GROUPS,
                            primary_metric=primary, secondary_metrics=secondary, main_result=verdict, scientific_verdict=verdict,
                            statistical_uncertainty=uncertainty, source_report=f"docs/{report}",
                            source_evidence=[p for p in files if p.startswith(f"docs/evidence/{id_}/")]))
    refit = json.loads((ROOT/"refit_approximation/verdict.json").read_bytes())
    pair = json.loads((ROOT/"pair_complementarity/report.json").read_bytes())
    expanded = json.loads((ROOT/"expanded_supervision/report.json").read_bytes())
    counts = {
        "final_release": {"count_type": "trajectories", "count": 368, "added_ledger_units": 23760},
        "final_consolidation": {"count_type": "trajectories", "count": 232, "added_ledger_units": 8352},
        "equal_resource": dict(count_type="matched acquisition trajectories",
                               **csv_counts("equal_resource/learning_curves.csv", ("dataset", "fold", "seed", "width", "method"), "cost"),
                               optimizer_cases=32, optimizer_case_units="catalogs, with separate solver runs"),
        "predictive_headroom": dict(count_type="reported binary supervised fit configurations",
                                    **csv_counts("predictive_headroom/oracle_models.csv",
                                                 ("dataset", "encoder", "representation", "supervision", "head"))),
        "balanced_factorial": dict(count_type="trajectories including prespecified sensitivity arms",
                                    **csv_counts("balanced_factorial/curves.csv", ("dataset", "seed", "method"), "cost")),
        "decision_identification": dict(count_type="development replay rows",
                                        count=len(json.loads((ROOT/"decision_identification/development_runs.json").read_bytes())),
                                        actions_and_costs="Separate by arm in the archived run and study report"),
        "decision_diagnostic": dict(count_type="fixed openings",
                                     **csv_counts("decision_diagnostic/paired_fixed_states.csv", ("dataset", "seed"))),
        "fixed_reference": dict(count_type="fixed opening records",
                                **csv_counts("fixed_reference/paired_results.csv", ("dataset", "seed", "sample")),
                                overlap="Includes previously observed openings"),
        "refit_approximation": {"count_type": "candidate probes", "count": refit["candidate_checks"],
                                "hypothetical_fits_nested": refit["candidate_checks"]*2, "ledger_units_per_probe": 1},
        "pair_complementarity": {"count_type": "pair catalogs", "count": sum(v["openings"] for v in pair["pairs"].values()),
                                 "pairs_nested": sum(v["pairs"] for v in pair["pairs"].values()), "ledger_units_per_pair": 2},
        "expanded_supervision": {"count_type": "trajectories", "count": sum(v["trajectories"] for v in expanded["cohorts"].values()),
                                 "added_ledger_units": sum(v["additional_adaptive_votes"] for v in expanded["cohorts"].values()),
                                 "including_opening_and_audits": sum(v["modeled_paid_cost"] for v in expanded["cohorts"].values())},
    }
    for study in studies:
        study["counting"] = counts.get(study["study"], {"source": study["source_report"],
                                                        "scope": "See stratified protocol denominators and costs in the source study"})
        if not Path(study["source_report"]).exists():
            raise FileNotFoundError(study["source_report"])
    with Path("docs/EXPERIMENT_LEDGER.csv").open(encoding="utf-8", newline="") as stream:
        legacy = list(csv.DictReader(stream))
    result = dict(scientific_checkpoint="13f0bfc", scope="Released development and mathematical evidence",
                  counting_rule="Never sum trajectories, probes, bootstrap draws and nested refits as independent observations.",
                  access_rule="Historical private archive inventories are referenced in existing study provenance. No sealed outer data are inventoried.",
                  studies=studies, historical_ledger=legacy, artifact_inventory=files)
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
