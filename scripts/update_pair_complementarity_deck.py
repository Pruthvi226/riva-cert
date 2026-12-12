"""Update the conclusion and handoff slides in the institutional PowerPoint."""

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
    if args.output.resolve() == args.source.resolve():
        raise ValueError("Use a separate output path before validation")
    evidence = json.loads(Path("docs/evidence/pair_complementarity/report.json").read_bytes())
    pairs = evidence["pairs"]
    total_pairs = sum(x["pairs"] for x in pairs.values())
    minimum_rank = min(x["exact_rank"] for x in pairs.values())
    max_ratio = max(x["runtime_ratio"] for x in pairs.values())
    midog = pairs["midog25"]["realized_regret_gain"]
    if evidence["gate_passed"]:
        raise ValueError("Slide language applies to the released negative gate")
    updates = {
        "ppt/slides/slide16.xml": {
            3: ("Matched scoring labels changed Brier by -0.03012 in simulated CAMELYON17 and +0.00086 in recorded MIDOG.",
                f"Expected single-vote benefit cleared the headroom threshold in {evidence['meaningful_single_menus']} of "
                f"{evidence['singleton_openings']} development menus."),
            4: ("MIDOG information ranked negatively. Recomputing gradients improved rank but failed to improve adaptive Brier.",
                f"Across {total_pairs:,} pairs, Newton's rank correlation with exact scores was at least {minimum_rank:.2f}, with "
                f"at most {max_ratio:.0%} of exact scoring wall time."),
            6: ("Risk with scoring versus training-only information changed Brier by +0.04810 and -0.00014.",
                f"On recorded MIDOG votes, Newton trailed the strongest published batch adaptation by "
                f"{abs(midog)*100:.2f} percentage points in worst-domain balanced accuracy."),
        },
        "ppt/slides/slide17.xml": {
            2: ("The matched audit controls separate scoring information from annotation spend.",
                "The matched pair study charged two votes per method and compared adaptations of six published methods."),
            3: ("The common-menu replay used official ActiveLab scoring and named singleton adaptations.",
                "No cohort passed the prospective gate. The research closes with the mathematical and development findings."),
            4: ("The development outcome roles include 126 and 128 MIDOG specimens.",
                "CAMELYON17 used simulated responses. Its compute limit left one of three menus unevaluated."),
        },
    }
    with ZipFile(args.source) as source, ZipFile(args.output, "w") as output:
        if source.testzip() is not None:
            raise ValueError("Damaged PowerPoint source")
        for entry in source.infolist():
            data = source.read(entry)
            if entry.filename in updates:
                data = update_text(data.decode("utf-8"), updates[entry.filename]).encode("utf-8")
            output.writestr(entry, data)


if __name__ == "__main__":
    main()
