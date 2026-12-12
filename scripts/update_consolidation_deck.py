"""Refresh conclusion slides in the institutional source while preserving native objects."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from update_publication_deck import update_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        raise ValueError("Use a separate path for the deck pending validation")
    report = json.loads(Path("docs/evidence/final_consolidation/report.json").read_bytes())
    values = {(r["dataset"], r["comparison"]): r["mean"] for r in report["effects"]}
    use_cam = values["camelyon17", "scoring_use_risk"]
    use_midog = values["midog25", "scoring_use_risk"]
    total_cam = values["camelyon17", "risk_with_scoring_total"]
    total_midog = values["midog25", "risk_with_scoring_total"]
    updates = {
        16: {
            3: ("Two-step Brier gains stayed below 0.005 versus one step at both openings.",
                f"Matched scoring labels changed Brier by {use_cam:+.5f} in simulated CAMELYON17 and {use_midog:+.5f} in recorded MIDOG."),
            5: ("Scientific priority and confirmatory predictive superiority remain unresolved.",
                "The arbitrary-cap separation is the strongest scoped result. Outer validation awaits approval."),
            6: ("Paid scoring looks promising in the CAMELYON17 simulator. Independent pathology validation is required.",
                f"Risk with scoring versus training-only information changed Brier by {total_cam:+.5f} and {total_midog:+.5f}."),
        },
        17: {
            2: ("Test whether independently scored risk can improve paid annotation decisions.",
                "The matched audit controls separate scoring information from annotation spend."),
            3: ("Assess canonical batch methods where data roles and budgets are comparable.",
                "The common-menu replay used official ActiveLab scoring and named singleton adaptations."),
            4: ("Expand independent patient/specimen coverage and evaluate clinically relevant tasks.",
                "The development outcome roles include 126 and 128 MIDOG specimens."),
        },
    }
    with ZipFile(args.source) as original, ZipFile(args.output, "w") as updated:
        if original.testzip() is not None:
            raise ValueError("Damaged source presentation")
        changes = {f"ppt/slides/slide{n}.xml": data for n, data in updates.items()}
        for file in original.infolist():
            part = original.read(file)
            if file.filename in changes:
                part = update_text(part.decode("utf-8"), changes[file.filename]).encode("utf-8")
            updated.writestr(file, part)


if __name__ == "__main__":
    main()
