"""Export paper draft tables from the published development evidence."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from plot_development_evidence import DISPLAY


def write_tables(destination, name, columns, rows, note):
    with (destination / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=columns + ["Experiment ID", "Configuration SHA-256", "Source SHA-256"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    display = [[row[column] for column in columns] for row in rows]
    markdown = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    markdown.extend("| " + " | ".join(row) + " |" for row in display)
    (destination / f"{name}.md").write_text("\n".join(markdown) + f"\n\n{note}\n")

    latex = [r"\begin{tabular}{" + "l" + "r" * (len(columns) - 1) + "}", r"\hline"]
    latex.extend(" & ".join(row).replace("%", r"\%").replace("_", r"\_") + r" \\" for row in [columns, *display])
    latex.extend([r"\hline", r"\end{tabular}"])
    (destination / f"{name}.tex").write_text("\n".join(latex) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evidence = json.loads(args.evidence.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    costs = ["Policy", "Total units", "Training units", "Scoring units", "Endpoint"]
    office = evidence["officehome"]
    office_budget = office["runs"][0]["budget"]
    office_rows = [
        {"Policy": DISPLAY[policy], "Total units": str(office_budget), "Training units": str(endpoint["training"]),
         "Scoring units": str(office_budget - endpoint["training"]),
         "Endpoint": f'{100 * endpoint["worst_balanced_accuracy"]:.2f}%',
         "Experiment ID": "officehome-reproduction-20261209",
         "Configuration SHA-256": office["configuration_sha256"], "Source SHA-256": office["summary_sha256"]}
        for policy, endpoint in office["mean_endpoints"].items()
    ]
    write_tables(args.output, "officehome_matched_budget", costs, office_rows,
                 "Mean worst-domain balanced accuracy across 20 development fold–seed pairs.")

    camelyon = evidence["camelyon17"]
    first = camelyon["runs"][0]
    cam_rows = [
        {"Policy": DISPLAY[policy], "Total units": str(first["budget"]),
         "Training units": str(first["endpoints"][policy]["training"]),
         "Scoring units": str(first["endpoints"][policy]["scoring"]), "Endpoint": f"{endpoint:.5f}",
         "Experiment ID": "camelyon17-reproduction-20261209",
         "Configuration SHA-256": camelyon["configuration_sha256"], "Source SHA-256": camelyon["summary_sha256"]}
        for policy, endpoint in camelyon["means"].items()
    ]
    write_tables(args.output, "camelyon17_matched_budget", costs, cam_rows,
                 "Mean worst-hospital patient-macro Brier across five paired development seeds.")
    hospitals = sorted(first["endpoints"]["entropy"]["hospital_patient_macro_brier"])
    hospital_rows = []
    for policy, row in zip(camelyon["means"], cam_rows, strict=True):
        hospital_rows.append({
            **{key: row[key] for key in ("Policy", "Experiment ID", "Configuration SHA-256", "Source SHA-256")},
            **{f"Hospital {hospital}": f"{mean(run['endpoints'][policy]['hospital_patient_macro_brier'][hospital] for run in camelyon['runs']):.5f}"
               for hospital in hospitals},
        })
    write_tables(args.output, "camelyon17_hospital_brier", ["Policy", *[f"Hospital {i}" for i in hospitals]],
                 hospital_rows, "Mean over paired seeds of the patient-macro outcome in each fixed development hospital.")

    benchmark = evidence["newton"]
    resources = ["Width", "Dense s", "Matrix-free s", "Dense MiB", "Matrix-free MiB"]
    newton_rows = [
        {"Width": str(row["dimension"]), "Dense s": f'{row["dense_seconds"]:.2f}',
         "Matrix-free s": f'{row["matrix_free_seconds"]:.2f}',
         "Dense MiB": f'{row["dense_rss_kib"] / 1024:.0f}', "Matrix-free MiB": f'{row["matrix_free_rss_kib"] / 1024:.0f}',
         "Experiment ID": "officehome-newton-reproduction-20261209",
         "Configuration SHA-256": office["configuration_sha256"], "Source SHA-256": benchmark["summary_sha256"]}
        for row in benchmark["rows"]
    ]
    write_tables(args.output, "newton_resources", resources, newton_rows,
                 "Four candidates. The configuration digest identifies the parent OfficeHome run. The comparison digest and width identify the solver measurements.")


if __name__ == "__main__":
    main()
