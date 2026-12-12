"""Export the holdout results without machine-specific library paths."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median


def summarize(raw):
    groups = defaultdict(list)
    failures = []
    direct = defaultdict(list)
    for case in raw["cases"]:
        key = (case["threads"], case["scenario"], case["width"], case["size"])
        if "error" in case:
            failures.append({**case})
            continue
        for query in case["queries"]:
            for method, result in query["methods"].items():
                if not result.get("optimum_match"):
                    failures.append({"case": key, "seed": case["seed"], "query": query["query"],
                                     "method": method, "result": result})
                if "absolute_error" in result:
                    groups[(*key, method)].append((case, result))
            direct[case["scenario"]].extend(query["direct_solve_checks"])

    rows = []
    for (threads, scenario, width, size, method), items in sorted(groups.items()):
        setup_ms = 1000 * median(case["setup_seconds"] for case, _ in items)
        query_ms = 1000 * median(result["seconds"] for _, result in items)
        rows.append(dict(
            threads=threads, scenario=scenario, width=width, candidates=size, method=method,
            queries=len(items), setup_ms=setup_ms, query_ms=query_ms,
            amortized_6_ms=query_ms + setup_ms / 6,
            cache_mib=median(case["cache_bytes"] / 2**20 for case, _ in items),
            fully_scored_percent=100 * median(result["evaluated"] / case["eligible"]
                                              for case, result in items),
            domain_evaluations_percent=100 * median(
                result["domain_evaluations"] / (case["eligible"] * case["domains"])
                for case, result in items),
            objective_matches=sum(result["optimum_match"] for _, result in items),
            index_matches=sum(result["same_index"] for _, result in items),
            max_absolute_error=max(result["absolute_error"] for _, result in items),
            max_relative_error=max(result["relative_error"] for _, result in items),
        ))
    limits = raw["config"]
    direct_summary = {
        scenario: dict(
            checks=len(checks),
            max_absolute_error=max(check["absolute_error"] for check in checks),
            outside_tolerance=sum(not math.isclose(
                check["cached_risk"], check["direct_risk"], rel_tol=limits["relative_tolerance"],
                abs_tol=limits["absolute_tolerance"]) for check in checks),
        ) for scenario, checks in sorted(direct.items()) if checks
    }
    summary = {key: raw[key] for key in ("git_sha", "config_sha256", "source_sha256", "hardware",
                                        "platform", "python", "numpy", "memory")}
    summary["blas"] = [{key: value for key, value in lib.items() if key != "filepath"}
                       for lib in raw["blas"]]
    summary.update(cases=len(raw["cases"]), direct_checks=direct_summary, failures=failures)
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("table", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    rows, summary = summarize(json.loads(args.raw.read_text(encoding="utf-8")))
    with args.table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    args.summary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
