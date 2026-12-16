"""Starter offline test: the contract files load and agree with each other.

Replace or extend this with tests for your evaluator: accepted inputs, rejected
inputs and boundary cases. Offline tests must not need API keys, network access
or licensed software.
"""
import json
from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parents[1]


def _load(name: str) -> dict:
    return json.loads((BENCHMARK_DIR / name).read_text(encoding="utf-8"))


def test_contract_files_share_one_task_id() -> None:
    task_id = _load("benchmark.json")["task_id"]
    assert _load("actionspace.json")["task_id"] == task_id
    assert _load("actioncost.json")["task_id"] == task_id
    assert _load("baseline_summary.json")["task_id"] == task_id


def test_action_ids_are_unique() -> None:
    ids = [action["id"] for action in _load("actionspace.json")["actions"]]
    assert ids and len(ids) == len(set(ids))
