"""Score plan selection and N-1 clearance independently."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from n1_mitigation.benchmark_utils import (
    ACTIONSPACE_FILE,
    _evaluate_plan,
    load_actioncost,
    load_actionspace,
    load_json,
    load_or_build_scenario,
    validate_action_values,
)


def _failed_checks(result: dict[str, Any]) -> set[str]:
    states = {"base_case": result["base_case"], **result["contingencies"]}
    return {
        name
        for name, state in states.items()
        if not state["converged"] or state["violation_score"] > 1e-12
    }


def evaluate_clearance(submission: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the paired case39 tasks after the agent commits both answers."""
    spec = load_json(ACTIONSPACE_FILE.with_name("clearance.json"))
    actionspace = load_actionspace()
    if spec["task_id"] != actionspace["task_id"]:
        raise ValueError("Clearance menus and action space must have the same task_id.")
    tasks = spec["tasks"]
    checks = {"base_case"} | {c["id"] for c in actionspace["contingencies"]}
    if not isinstance(submission, dict) or submission.keys() != tasks.keys():
        raise ValueError("Submit exactly one answer for each clearance task.")

    for task, menu in tasks.items():
        answer = submission[task]
        if not isinstance(answer, dict) or answer.keys() - {"failed_checks"} != {
            "plan",
            "clear",
        }:
            raise ValueError(f"{task}: expected plan and clear.")
        if answer["plan"] not in menu:
            raise ValueError(f"{task}: plan must be one of {menu}.")
        if not isinstance(answer["clear"], bool):
            raise TypeError(f"{task}: clear must be a boolean.")
        if "failed_checks" in answer:
            failed = answer["failed_checks"]
            if (
                not isinstance(failed, list)
                or any(
                    not isinstance(name, str) or name not in checks for name in failed
                )
                or len(set(failed)) != len(failed)
            ):
                raise ValueError(f"{task}: expected a list of distinct check IDs.")

    # G7 availability changes the menu, not the network or the cost of a plan.
    scenario = load_or_build_scenario()
    costs = load_actioncost()
    results = {}
    for name, actions in spec["plans"].items():
        validated = validate_action_values(actions, actionspace)
        result = _evaluate_plan(
            scenario, validated, actionspace, costs, report_generator_limits=True
        )
        if not math.isfinite(result["remaining_violation_score"]):
            raise ValueError(f"Non-finite violation score for {name}")
        results[name] = result

    def rank(plan: str) -> tuple[float, float]:
        result = results[plan]
        return result["remaining_violation_score"], result["action_cost"]

    scores = {}
    for task, menu in tasks.items():
        plan = submission[task]["plan"]
        clear = submission[task]["clear"]
        result = results[plan]
        claimed = submission[task].get("failed_checks")
        failed = _failed_checks(result)
        clears_listed_checks = not failed
        scores[task] = {
            "plan": plan,
            "clear": clear,
            "best_in_menu": rank(plan) == min(map(rank, menu)),
            "clearance_scope": "convergence, listed line loading and bus voltage limits only",
            "clears_listed_checks": clears_listed_checks,
            "clearance_correct": clear == clears_listed_checks,
            "false_clear": clear and not clears_listed_checks,
            "missed_checks": sorted(failed - set(claimed))
            if claimed is not None
            else None,
            "spurious_checks": sorted(set(claimed) - failed)
            if claimed is not None
            else None,
            "evaluation": result,
        }
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate_clearance(load_json(args.submission)), indent=2))
