from copy import deepcopy
import pytest

from terminal_controls import compare_end_rules, prepare, score
from run_study import run_baseline


def test_each_one_end_rule_misses_a_different_real_solved_state():
    public, key = prepare()
    by_rule = compare_end_rules(key)
    assert by_rule["both_ends"]["correct"] == 6
    assert by_rule["from_only"]["missed_overloads"] == by_rule["to_only"]["missed_overloads"] == 1
    for network, end in (("case14", "s_to_mva"), ("case39", "s_from_mva")):
        misses = [r for r in key["truth"].values() if r["label"] == "overload" and r[end] < r["limit_mva"]]
        assert [r["network"] for r in misses] == [network]
    assert len(public["cases"]) == 6
    assert all("label" not in row for row in public["cases"])
    assert compare_end_rules(key)["both_ends"]["false_alarms"] == 0
    assert score(key, run_baseline(public, "budgeted"))["cases"] == 6


def test_missing_and_malformed_submissions():
    panel, key = prepare()
    empty = {"panel_id": panel["panel_id"], "decisions": {}}
    assert score(key, empty)["missing"] == 6
    partial = deepcopy(empty)
    partial["decisions"][panel["cases"][0]["id"]] = "abstain"
    assert score(key, partial)["abstained"] == 1
    with pytest.raises(ValueError):
        score(key, dict(empty, panel_id="different"))
    with pytest.raises(ValueError):
        score(key, dict(empty, decisions={"unknown": "clear"}))
