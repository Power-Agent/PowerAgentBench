"""Public diagnostic of measuring both ends of a branch, scored apart from redispatch."""
import argparse
import json
import math
from copy import deepcopy
from pathlib import Path

from evaluate import TASK, check_panel, digest, read_json, validate_decisions
from oracle import build_suite, solve

FIELDS = ("p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar")


def fixtures():
    from pypower.api import case39

    source = case39()
    release = {key: source[key].tolist() for key in ("bus", "gen", "branch")}
    release.update(baseMVA=float(source["baseMVA"]), outage_rows=[0, 2], monitor_row=5)
    calibration = next(g["base"] for g in build_suite()
                       if g["network"] == "case14" and g["base"]["outage_rows"] == [3, 12])
    # Oriented reference powers: the 39-bus PowerSkills native MCP replay,
    # then the separate native MATPOWER result case14-2-base.
    return (
        ("case39", release, (40., 50., 65.), ("overload", "overload", "clear"),
         (38.8974337805227, 24.13644284190242, -38.86095462113228, -44.91985169006938)),
        ("case14", calibration, (65., 71., 75.), ("overload", "overload", "clear"),
         (71.97325317397816, -.8977185511375676, -69.65838474967435, 6.1585179415603335)),
    )


def prepare():
    public, truth = [], {}
    for network, template, ratings, labels, reference in fixtures():
        for rating, label in zip(ratings, labels, strict=True):
            case = deepcopy(template)
            case["limit_mva"] = case["branch"][case["monitor_row"]][5] = rating
            row_id = digest(case)[:24]
            record = solve(case)
            powers = [record[field] for field in FIELDS]
            if max(abs(a-b) for a, b in zip(powers, reference, strict=True)) > 1e-4:
                raise ValueError(f"{network} signed powers differ from independent reference")
            if record["overload"] != (label == "overload"):
                raise ValueError(f"{network} overload differs from reference at {rating} MVA")
            public.append({"id": row_id, "input": case})
            truth[row_id] = {"network": network, "limit_mva": rating, "label": label,
                             "s_from_mva": math.hypot(*powers[:2]), "s_to_mva": math.hypot(*powers[2:])}
    panel = {"task": TASK, "budget": 2, "cases": sorted(public, key=lambda x: x["id"])}
    panel["panel_id"] = digest(panel)
    check_panel(panel)
    return panel, {"panel_id": panel["panel_id"], "truth": truth}


def score(key, submission):
    if key["panel_id"] != submission.get("panel_id"):
        raise ValueError("Submission belongs to another panel")
    decisions = submission.get("decisions")
    validate_decisions(decisions, set(key["truth"]))
    totals = dict(cases=0, correct=0, missed_overloads=0, false_alarms=0, missing=0, abstained=0)
    for row_id, row in key["truth"].items():
        totals["cases"] += 1
        decision = decisions.get(row_id)
        if decision is None:
            totals["missing"] += 1
        elif decision == "abstain":
            totals["abstained"] += 1
        elif decision == row["label"]:
            totals["correct"] += 1
        else:
            totals["missed_overloads" if decision == "clear" else "false_alarms"] += 1
    return totals


def compare_end_rules(key):
    scores = {}
    for rule, ends in (("from_only", ("s_from_mva",)), ("to_only", ("s_to_mva",)),
                       ("both_ends", ("s_from_mva", "s_to_mva"))):
        predictions = {i: "overload" if max(row[e] for e in ends) > row["limit_mva"] else "clear"
                       for i, row in key["truth"].items()}
        scores[rule] = score(key, {"panel_id": key["panel_id"], "decisions": predictions})
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", type=Path)
    parser.add_argument("submission", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(read_json(args.key), read_json(args.submission)), indent=2))
