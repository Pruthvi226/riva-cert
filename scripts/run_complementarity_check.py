"""Verify local predictive-variance complementarity with exact arithmetic."""
import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path


def variance(actions, selected):
    predictive = Fraction(1)
    nuisance = Fraction(1)
    cross = Fraction(0)
    for name in selected:
        a, b = actions[name]
        predictive += a * a
        nuisance += b * b
        cross += a * b
    return 1 / (predictive - cross * cross / nuisance)


def enumerate_pairs(actions):
    candidates = list(combinations(actions, 2))
    exact = min(candidates, key=lambda pair: variance(actions, pair))
    first = min(actions, key=lambda name: variance(actions, (name,)))
    second = min((name for name in actions if name != first),
                 key=lambda name: variance(actions, (first, name)))
    greedy = (first, second)
    regret = variance(actions, greedy) - variance(actions, exact)
    return {
        "action_vectors": {name: list(map(str, vector)) for name, vector in actions.items()},
        "singleton_variance": {name: str(variance(actions, (name,))) for name in actions},
        "pair_variance": {" + ".join(pair): str(variance(actions, pair)) for pair in candidates},
        "exact": exact, "greedy": greedy, "greedy_regret": str(regret),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    path = parser.parse_args().output
    training_calibration = {"training": (1, 1), "calibration": (0, 1)}
    subsets = ((), ("training",), ("calibration",), ("training", "calibration"))
    outcomes = [variance(training_calibration, group) for group in subsets]
    expected = [Fraction(1), Fraction(2, 3), Fraction(1), Fraction(3, 5)]
    if outcomes != expected:
        raise RuntimeError(f"Controlled example failed: {outcomes}")
    example = enumerate_pairs({
        "training": (1, 3), "calibration": (0, 4), "direct_label": (Fraction(1, 2), 0),
    })
    if (example["exact"] != ("training", "calibration")
            or example["greedy"] != ("direct_label", "training")):
        raise RuntimeError(f"Greedy counterexample failed: {example}")
    report = {
        "scope": "Two-parameter linear-Gaussian information model with identity prior precision",
        "action_cost": 1,
        "controlled_variance": {(" + ".join(group) or "initial"): str(outcome)
                                for group, outcome in zip(subsets, outcomes, strict=True)},
        "calibration_gain_given_training": str(outcomes[1] - outcomes[3]),
        "two_action_budget": example,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
