"""Change native research text while preserving the institutional deck template."""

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
        raise ValueError("Use a separate output for deck validation")
    cohorts = json.loads(Path("docs/evidence/expanded_supervision/report.json").read_bytes())["cohorts"]
    study = cohorts["midog25"]["arms"]
    low, high = (study[str(k)]["results"]["E"]["area"] for k in (64, 256))
    control = study["256"]["results"]["bemps"]["area"]
    updates = {
        "ppt/slides/slide16.xml": {
            6: ("On recorded MIDOG votes, Newton trailed the strongest published batch adaptation by 0.03 percentage points in worst-domain balanced accuracy.",
                f"More opening votes raised MIDOG's RIVA balanced-accuracy area from {low:.3f} to {high:.3f}. "
                f"BEMPS reached {control:.3f} at the same cost."),
            7: ("Conclusion and Future Directions", "Research conclusions"),
        },
        "ppt/slides/slide17.xml": {
            0: ("Review the manuscript, supplement and completed development evidence.",
                "The manuscript, proofs and beginner's guide are ready for author and supervisor review."),
            2: ("The matched pair study charged two votes per method and compared adaptations of six published methods.",
                "The larger training study compared 64 and 256 opening votes on four development datasets."),
            3: ("No cohort passed the prospective gate. The research closes with the mathematical and development findings.",
                "At 256 opening votes, no cohort reached the 1-point predictive advantage target."),
            4: ("CAMELYON17 used simulated responses. Its compute limit left one of three menus unevaluated.",
                "CAMELYON17 used simulated responses. MIDOG used recorded votes and a panel reference."),
            5: ("Reproduce development experiments from authorized archived representations.",
                "The release includes the matched learning curves, numerical comparisons and experiment manifest."),
            9: ("Plan of Action for Remaining Work", "Final evidence and review requirements"),
        },
    }
    with ZipFile(args.source) as source, ZipFile(args.output, "w") as output:
        assert source.testzip() is None
        for entry in source.infolist():
            data = source.read(entry)
            if entry.filename in updates:
                data = update_text(data.decode("utf-8"), updates[entry.filename]).encode("utf-8")
            output.writestr(entry, data)


if __name__ == "__main__":
    main()
