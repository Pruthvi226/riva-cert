"""Generate the manuscript and explanation table directly from measured results."""

import json
from pathlib import Path


def main():
    report = json.loads(Path("docs/evidence/expanded_supervision/report.json").read_bytes())
    labels = {"camelyon17": "CAMELYON17", "midog25": "MIDOG25", "cifar10n": "CIFAR-10N", "officehome": "OfficeHome"}
    methods = {"bait": "BAIT", "badge": "BADGE", "epig": "EPIG", "bemps": "BEMPS",
               "activelab": "ActiveLab", "entropy": "entropy", "random": "random"}
    rows = []
    for cohort, body in report["cohorts"].items():
        low, high = (body["arms"][str(n)] for n in (64, 256))
        if all(abs(r["area"]-high["results"]["E"]["area"]) < 1e-12 for r in high["results"].values()):
            comparator = "all tied"
        else:
            comparator = methods[high["best_control"]]
        best = high["results"][high["best_control"]]["area"]
        rows.append(f'{labels[cohort]} & {low["results"]["E"]["area"]:.4f} & '
                    f'{high["results"]["E"]["area"]:.4f} & {comparator} ({best:.4f}) \\\\')
    table = [
        r"\begin{table}[!htbp]\centering\small",
        r"\caption{Normalized worst-domain balanced-accuracy area over 16 additional votes. "
        r"The last column gives the strongest observed matched control with 256 opening votes.}",
        r"\label{tab:expanded-supervision}",
        r"\begin{tabular}{lrrl}\toprule",
        r"Cohort & RIVA, 64 & RIVA, 256 & Control, 256\\ \midrule",
        *rows, r"\bottomrule\end{tabular}", r"\end{table}",
    ]
    Path("paper/overleaf/tables/expanded_summary.tex").write_text("\n".join(table)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
