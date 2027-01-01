"""Offline tests for the DER incident-triage benchmark.

Runs without API keys, network access or the `odse` package. The evaluator is a
faithful offline mirror of odse.detectors.PhysicalHeuristicDetector, and these
tests pin the expected detections on the bundled fixtures plus the contract-file
consistency the repository validator checks.
"""
import json
import sys
from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_DIR))
from evaluator import evaluate, detect, load_telemetry  # noqa: E402


def _load(name: str) -> dict:
    return json.loads((BENCHMARK_DIR / name).read_text(encoding="utf-8"))


# --- evaluator behavior on known fixtures ----------------------------------


def test_noon_dropout_produces_single_critical_binary_dropout() -> None:
    report = evaluate(BENCHMARK_DIR / "examples" / "noon_dropout.csv", 5.5)
    assert report["count"] == 1
    assert report["critical"] == 1
    assert report["warning"] == 0
    assert report["detector_types"] == ["binary_dropout"]
    ev = report["anomalies"][0]
    assert ev["detector_type"] == "binary_dropout"
    assert ev["severity"] == "critical"
    assert ev["timestamp"] == "2024-06-15T12:00:00Z"


def test_multi_detector_produces_dropout_and_cusum_events() -> None:
    report = evaluate(BENCHMARK_DIR / "examples" / "multi_detector.csv", 5.5)
    types = set(report["detector_types"])
    assert "binary_dropout" in types
    assert "rolling_cusum" in types
    assert report["critical"] == 4
    assert report["count"] >= 5


def test_thermal_divergence_produces_warning_events() -> None:
    report = evaluate(BENCHMARK_DIR / "examples" / "thermal_divergence.csv", 5.5)
    assert report["detector_types"] == ["thermal_divergence"]
    assert report["warning"] == 4
    assert report["critical"] == 0


def test_evaluator_rejects_nonpositive_rated_capacity() -> None:
    try:
        detect(load_telemetry(BENCHMARK_DIR / "examples" / "noon_dropout.csv"), 0.0)
    except ValueError:
        return
    raise AssertionError("expected ValueError for non-positive rated_capacity_kw")


# --- contract file consistency ----------------------------------------------


def test_contract_files_share_one_task_id() -> None:
    task_id = _load("benchmark.json")["task_id"]
    assert _load("actionspace.json")["task_id"] == task_id
    assert _load("actioncost.json")["task_id"] == task_id
    assert _load("baseline_summary.json")["task_id"] == task_id


def test_action_ids_are_unique() -> None:
    ids = [a["id"] for a in _load("actionspace.json")["actions"]]
    assert ids and len(ids) == len(set(ids))


def test_solution_template_matches_fixture_anomaly_shape() -> None:
    template = _load("solution_template.json")
    assert "cases" in template
    for case in template["cases"]:
        assert "telemetry_path" in case and "rated_capacity_kw" in case
        for anomaly in case["anomalies"]:
            assert "timestamp" in anomaly
            assert "detector_type" in anomaly
            assert "severity" in anomaly


def test_evaluator_agrees_with_solution_template_on_noon_dropout() -> None:
    template = _load("solution_template.json")
    noon = next(c for c in template["cases"] if c["telemetry_path"].endswith("noon_dropout.csv"))
    expected = {(a["timestamp"], a["detector_type"], a["severity"]) for a in noon["anomalies"]}
    report = evaluate(BENCHMARK_DIR / noon["telemetry_path"], noon["rated_capacity_kw"])
    got = {(a["timestamp"], a["detector_type"], a["severity"]) for a in report["anomalies"]}
    assert got == expected


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))