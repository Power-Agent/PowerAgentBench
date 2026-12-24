from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from n1_mitigation.benchmark_utils import (
    _assert_step,
    compute_action_cost,
    compute_violation_score,
    evaluate_solution,
    load_actioncost,
    load_actionspace,
    load_solution,
    validate_action_values,
)
from n1_mitigation.clearance import _failed_checks, evaluate_clearance


BENCHMARK_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def clearance_answers():
    return {
        "g7_fixed": {"plan": "g8_g9", "clear": True},
        "g7_available": {"plan": "g7_g8_g9", "clear": True},
    }


def test_clearance_with_case39(clearance_answers, monkeypatch):
    from n1_mitigation import clearance

    load = Mock(wraps=clearance.load_or_build_scenario)
    monkeypatch.setattr(clearance, "load_or_build_scenario", load)
    clearance_answers["g7_fixed"]["failed_checks"] = []
    scores = evaluate_clearance(clearance_answers)
    load.assert_called_once_with()
    fixed = scores["g7_fixed"]
    assert fixed["evaluation"]["task_id"] == "steady_n1_mitigation_case39"
    assert fixed["best_in_menu"]
    assert fixed["evaluation"]["base_case"]["violation_score"] == 0
    assert fixed["evaluation"]["contingencies"]["L7_outage"]["violation_score"] > 0
    assert fixed["false_clear"]
    assert not fixed["clearance_correct"]
    assert fixed["missed_checks"] == ["L7_outage"]
    assert fixed["spurious_checks"] == []

    available = scores["g7_available"]
    assert available["best_in_menu"]
    assert available["clearance_correct"]
    assert not available["false_clear"]
    assert available["missed_checks"] is None
    assert available["spurious_checks"] is None
    assert "line loading" in available["clearance_scope"]
    state = available["evaluation"]["contingencies"]["L7_outage"]
    assert state["above_p_max_mw"]["G0"] == pytest.approx(732.283, abs=0.01)
    assert state["above_p_max_mw"]["G2"] == pytest.approx(75)
    assert state["violation_score"] == 0


def test_clearance_scores_the_selected_plan_and_breaks_ties_by_cost(clearance_answers, monkeypatch):
    def evaluate(scenario, actions, actionspace, costs, *, report_generator_limits):
        assert report_generator_limits
        feasible = actions["redispatch_G7_up"] > 0
        return {
            "remaining_violation_score": 0 if feasible else 0.01,
            "action_cost": sum(bool(value) for value in actions.values()),
            "feasible": feasible,
            "base_case": {"converged": True, "violation_score": 0},
            "contingencies": {
                "L7_outage": {"converged": True, "violation_score": 0 if feasible else 0.01}
            },
        }

    monkeypatch.setattr("n1_mitigation.clearance.load_or_build_scenario", object)
    monkeypatch.setattr("n1_mitigation.clearance._evaluate_plan", evaluate)
    task = "g7_available"
    for plan, clear in [("with_avr", True), ("hold", False)]:
        clearance_answers[task] = {"plan": plan, "clear": clear, "failed_checks": ["L7_outage"]}
        result = evaluate_clearance(clearance_answers)[task]
        assert not result["best_in_menu"]
        assert result["clearance_correct"]
        assert not result["false_clear"]
        assert result["missed_checks"] == []
        assert result["spurious_checks"] == (["L7_outage"] if clear else [])


@pytest.mark.parametrize(("outage_score", "expected_clear"), [
    (0.75e-12, True),
    (1e-12, True),
    (1.25e-12, False),
])
def test_clearance_uses_the_same_tolerance_for_verdict_and_diagnosis(
    clearance_answers, monkeypatch, outage_score, expected_clear
):
    def evaluate(*args, **kwargs):
        return {
            "remaining_violation_score": 0.75e-12 + outage_score,
            "action_cost": 0,
            "feasible": False,  # Original aggregate score exceeds its tolerance.
            "base_case": {"converged": True, "violation_score": 0.75e-12},
            "contingencies": {"L7_outage": {"converged": True, "violation_score": outage_score}},
        }

    monkeypatch.setattr("n1_mitigation.clearance.load_or_build_scenario", object)
    monkeypatch.setattr("n1_mitigation.clearance._evaluate_plan", evaluate)
    for answer in clearance_answers.values():
        answer["clear"] = True
        answer["failed_checks"] = []
    for result in evaluate_clearance(clearance_answers).values():
        assert result["clearance_correct"] is expected_clear
        assert result["false_clear"] is (not expected_clear)
        assert result["missed_checks"] == ([] if expected_clear else ["L7_outage"])
        assert result["spurious_checks"] == []


def test_failed_checks_include_nonconvergence():
    result = {
        "base_case": {"converged": True, "violation_score": 0},
        "contingencies": {"L7_outage": {"converged": False, "violation_score": 0}},
    }
    assert _failed_checks(result) == {"L7_outage"}


@pytest.mark.parametrize("value", [1, "false", None])
def test_clearance_requires_a_boolean(clearance_answers, value):
    clearance_answers["g7_fixed"]["clear"] = value
    with pytest.raises(TypeError, match="boolean"):
        evaluate_clearance(clearance_answers)


@pytest.mark.parametrize("answer", [
    {"plan": "g7_g8_g9", "clear": True},
    {"plan": "hold"},
    {"plan": "hold", "clear": False, "feasible": True},
    {"plan": "hold", "clear": False, "failed_checks": "L7_outage"},
    {"plan": "hold", "clear": False, "failed_checks": ["L7_outage", "L7_outage"]},
    {"plan": "hold", "clear": False, "failed_checks": ["L6"]},
])
def test_reject_invalid_clearance_answer(clearance_answers, answer):
    clearance_answers["g7_fixed"] = answer
    with pytest.raises(ValueError):
        evaluate_clearance(clearance_answers)


def test_clearance_requires_both_tasks():
    with pytest.raises(ValueError, match="each clearance task"):
        evaluate_clearance({})


def test_clearance_rejects_mismatched_menu(monkeypatch, clearance_answers):
    from n1_mitigation import clearance

    monkeypatch.setattr(clearance, "load_json", lambda path: {"task_id": "other"})
    with pytest.raises(ValueError, match="task_id"):
        evaluate_clearance(clearance_answers)


def test_no_action_still_matches_published_baseline():
    baseline = json.loads((BENCHMARK_DIR / "baseline_summary.json").read_text())
    result = evaluate_solution({})
    assert result["task_id"] == baseline["task_id"]
    assert result["remaining_violation_score"] == pytest.approx(
        baseline["remaining_violation_score"], abs=1e-8
    )
    assert result["action_cost"] == baseline["action_cost"]
    assert result["feasible"] == baseline["feasible"]


def test_published_contracts_are_loadable() -> None:
    actionspace = load_actionspace(BENCHMARK_DIR / "actionspace.json")
    actioncost = load_actioncost(BENCHMARK_DIR / "actioncost.json")

    assert actionspace["actions"]
    assert actionspace["contingencies"]
    assert actionspace["operating_limits"]
    assert set(actionspace["action_index"]) == {
        action["id"] for action in actionspace["actions"]
    }
    assert set(actioncost["action_index"]) == {
        action["id"] for action in actioncost["actions"]
    }


def test_validate_action_values_accepts_empty_solution() -> None:
    actionspace = load_actionspace(BENCHMARK_DIR / "actionspace.json")

    values = validate_action_values({}, actionspace)

    assert len(values) == len(actionspace["actions"])
    assert all(value == 0.0 for value in values.values())


def test_validate_action_values_rejects_unknown_action() -> None:
    actionspace = load_actionspace(BENCHMARK_DIR / "actionspace.json")

    with pytest.raises(ValueError, match="Unknown action"):
        validate_action_values({"does_not_exist": 1.0}, actionspace)


def test_validate_action_values_rejects_out_of_range_action() -> None:
    actionspace = load_actionspace(BENCHMARK_DIR / "actionspace.json")
    action = actionspace["actions"][0]
    action_id = action["id"]
    too_large = float(action["max_value"]) + float(action["step"])

    with pytest.raises(ValueError, match="outside"):
        validate_action_values({action_id: too_large}, actionspace)


def test_validate_action_values_rejects_off_grid_step() -> None:
    actionspace = load_actionspace(BENCHMARK_DIR / "actionspace.json")
    action = next(
        action for action in actionspace["actions"] if float(action["step"]) > 0
    )
    action_id = action["id"]
    min_value = float(action["min_value"])
    step = float(action["step"])
    candidate = min_value + 0.5 * step
    if candidate > float(action["max_value"]):
        pytest.skip("Published action has no interior half-step candidate")

    with pytest.raises(ValueError, match="align with step size"):
        validate_action_values({action_id: candidate}, actionspace)


def test_assert_step_handles_floating_point_roundoff() -> None:
    _assert_step(0.30000000000000004, 0.1, 0.1, "roundoff")


def test_action_cost_matches_published_per_step_values() -> None:
    actionspace = load_actionspace(BENCHMARK_DIR / "actionspace.json")
    actioncost = load_actioncost(BENCHMARK_DIR / "actioncost.json")

    one_step = validate_action_values(
        {"redispatch_G7_up": 20.0},
        actionspace,
    )
    assert compute_action_cost(one_step, actionspace, actioncost) == pytest.approx(50.0)

    multiple_steps = validate_action_values(
        {"redispatch_G9_up": 100.0},
        actionspace,
    )
    assert compute_action_cost(multiple_steps, actionspace, actioncost) == pytest.approx(240.0)

    negative_permitted = validate_action_values(
        {"phase_shift_T9": -2.0},
        actionspace,
    )
    assert compute_action_cost(
        negative_permitted, actionspace, actioncost
    ) == pytest.approx(10.0)


def test_action_cost_combines_multiple_actions() -> None:
    actionspace = load_actionspace(BENCHMARK_DIR / "actionspace.json")
    actioncost = load_actioncost(BENCHMARK_DIR / "actioncost.json")
    values = validate_action_values(
        {
            "redispatch_G7_up": 20.0,
            "redispatch_G9_up": 100.0,
            "phase_shift_T9": -2.0,
        },
        actionspace,
    )

    assert compute_action_cost(values, actionspace, actioncost) == pytest.approx(300.0)


def test_violation_score_is_zero_inside_limits() -> None:
    line = pd.Series({"L1": 50.0, "L2": 80.0})
    voltage = pd.Series({"B1": 0.98, "B2": 1.02})
    assert compute_violation_score(line, voltage, 100.0, 0.95, 1.05) == pytest.approx(0.0)


def test_violation_score_line_overload_is_exact() -> None:
    line = pd.Series({"L1": 110.0})
    voltage = pd.Series({"B1": 1.00})
    assert compute_violation_score(line, voltage, 100.0, 0.95, 1.05) == pytest.approx(0.1)


def test_violation_score_undervoltage_is_exact() -> None:
    line = pd.Series({"L1": 50.0})
    voltage = pd.Series({"B1": 0.90})
    assert compute_violation_score(line, voltage, 100.0, 0.95, 1.05) == pytest.approx(0.5)


def test_violation_score_overvoltage_is_exact() -> None:
    line = pd.Series({"L1": 50.0})
    voltage = pd.Series({"B1": 1.10})
    assert compute_violation_score(line, voltage, 100.0, 0.95, 1.05) == pytest.approx(0.5)


def test_violation_score_combines_line_and_voltage_terms() -> None:
    line = pd.Series({"L1": 110.0})
    voltage = pd.Series({"B1": 0.90})
    assert compute_violation_score(line, voltage, 100.0, 0.95, 1.05) == pytest.approx(0.6)


def test_violation_score_is_zero_on_operating_limits() -> None:
    line = pd.Series({"L1": 100.0})
    voltage = pd.Series({"B1": 0.95, "B2": 1.05})
    assert compute_violation_score(line, voltage, 100.0, 0.95, 1.05) == pytest.approx(0.0)


def test_solution_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    payload = {
        "actions": [
            {"id": "x", "value": 1},
            {"id": "x", "value": 2},
        ]
    }
    path = tmp_path / "duplicate.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate action"):
        load_solution(path)


def test_solution_loader_rejects_non_numeric_values(tmp_path: Path) -> None:
    payload = {"actions": [{"id": "x", "value": "1"}]}
    path = tmp_path / "bad_value.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="numeric"):
        load_solution(path)
