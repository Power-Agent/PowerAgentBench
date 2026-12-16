#!/usr/bin/env python3
"""Check every benchmark folder against the standard in AGENTS.md.

Usage, from the repository root:

    python tools/validate_benchmarks.py                 # validate all benchmarks
    python tools/validate_benchmarks.py --list          # print the benchmark catalog
    python tools/validate_benchmarks.py --ci-matrix     # JSON test matrix for CI
    python tools/validate_benchmarks.py --ci-matrix --changed-from origin/main
    python tools/validate_benchmarks.py --ci-matrix --github-output "$GITHUB_OUTPUT"

Standard library only, so it runs before any benchmark environment is installed.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
TEMPLATE_DIR = BENCHMARKS_DIR / "_template"

SCHEMA_VERSION = "1.0"
CATEGORIES = ("steady", "dynamic")
INTERFACES = ("solution-file", "tool-loop", "mcp-server", "harness")
DIRECTIONS = ("minimize", "maximize")
CONTRACT_FILES = (
    "benchmark.json",
    "actionspace.json",
    "actioncost.json",
    "solution_template.json",
    "baseline_summary.json",
)
ENV_FILES = ("pyproject.toml", "requirements.txt")
SUMMARY_HEADING = "## Benchmark summary"
SUMMARY_ROWS = (
    "Task",
    "Agent sees",
    "Hidden from agent",
    "Action space",
    "Budget and cost",
    "Scoring",
    "Baselines",
    "Environment",
)
NAME_RE = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")
LEVEL_RE = re.compile(r"^(level|lvl|l)_?\d+$")
TASK_ID_RE = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")
# Paths outside a benchmark folder that can change any benchmark's test outcome.
SHARED_PREFIXES = ("cases/", "tools/", ".github/")


def find_benchmarks() -> list[Path]:
    found: list[Path] = []
    for category in CATEGORIES:
        category_dir = BENCHMARKS_DIR / category
        if not category_dir.is_dir():
            continue
        found.extend(sorted(p for p in category_dir.iterdir() if p.is_dir()))
    return found


def _load_json(path: Path, errors: list[str]) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        errors.append(f"{path.name}: cannot be read as JSON ({exc})")
        return None
    if not isinstance(payload, dict):
        errors.append(f"{path.name}: top level must be a JSON object")
        return None
    return payload


def _require(payload: dict[str, Any], key: str, kind: type | tuple[type, ...], where: str, errors: list[str]) -> Any:
    if key not in payload:
        errors.append(f"{where}: missing required field '{key}'")
        return None
    value = payload[key]
    if not isinstance(value, kind) or (kind is not bool and isinstance(value, bool)):
        expected = kind.__name__ if isinstance(kind, type) else " or ".join(k.__name__ for k in kind)
        errors.append(f"{where}: field '{key}' must be of type {expected}")
        return None
    return value


def _nonempty_str(payload: dict[str, Any], key: str, where: str, errors: list[str]) -> str | None:
    value = _require(payload, key, str, where, errors)
    if value is not None and not value.strip():
        errors.append(f"{where}: field '{key}' must not be empty")
        return None
    return value


def _check_benchmark_json(bench: Path, meta: dict[str, Any], errors: list[str]) -> None:
    where = "benchmark.json"
    category, name = bench.parent.name, bench.name

    if _require(meta, "schema_version", str, where, errors) not in (None, SCHEMA_VERSION):
        errors.append(f"{where}: schema_version must be '{SCHEMA_VERSION}'")
    if meta.get("id") != f"{category}/{name}":
        errors.append(f"{where}: 'id' must be '{category}/{name}' to match the folder")
    if meta.get("category") != category:
        errors.append(f"{where}: 'category' must be '{category}' to match the parent folder")
    task_id = _nonempty_str(meta, "task_id", where, errors)
    if task_id and not TASK_ID_RE.match(task_id):
        errors.append(f"{where}: 'task_id' must be lowercase snake_case")
    _nonempty_str(meta, "title", where, errors)
    _nonempty_str(meta, "summary", where, errors)
    _require(meta, "tags", list, where, errors)
    _require(meta, "cases", list, where, errors)
    _require(meta, "licensed_software", list, where, errors)

    simulator = _require(meta, "simulator", dict, where, errors)
    if simulator is not None:
        _nonempty_str(simulator, "name", f"{where} simulator", errors)
        _require(simulator, "open_source", bool, f"{where} simulator", errors)

    interface = _require(meta, "interface", str, where, errors)
    if interface is not None and interface not in INTERFACES:
        errors.append(f"{where}: 'interface' must be one of {', '.join(INTERFACES)}")

    scoring = _require(meta, "scoring", dict, where, errors)
    if scoring is not None:
        _nonempty_str(scoring, "primary_metric", f"{where} scoring", errors)
        _nonempty_str(scoring, "ranking_rule", f"{where} scoring", errors)
        _nonempty_str(scoring, "evaluator", f"{where} scoring", errors)
        direction = _require(scoring, "direction", str, f"{where} scoring", errors)
        if direction is not None and direction not in DIRECTIONS:
            errors.append(f"{where} scoring: 'direction' must be one of {', '.join(DIRECTIONS)}")

    environment = _require(meta, "environment", dict, where, errors)
    if environment is not None:
        _nonempty_str(environment, "python", f"{where} environment", errors)
        _nonempty_str(environment, "install", f"{where} environment", errors)
        env_file = _nonempty_str(environment, "file", f"{where} environment", errors)
        if env_file and not (bench / env_file).is_file():
            errors.append(f"{where} environment: file '{env_file}' does not exist in the benchmark folder")

    tests = _require(meta, "tests", dict, where, errors)
    if tests is not None:
        if "command" not in tests:
            errors.append(f"{where} tests: missing required field 'command'")
        elif tests["command"] is None:
            if not str(tests.get("note", "")).strip():
                errors.append(f"{where} tests: a null 'command' needs a 'note' explaining why")
        elif not isinstance(tests["command"], str) or not tests["command"].strip():
            errors.append(f"{where} tests: 'command' must be a non-empty string or null")
        versions = tests.get("python", [])
        if not isinstance(versions, list) or not all(isinstance(v, str) for v in versions):
            errors.append(f"{where} tests: 'python' must be a list of version strings such as \"3.11\"")

    maintainers = _require(meta, "maintainers", list, where, errors)
    if maintainers is not None and not maintainers:
        errors.append(f"{where}: 'maintainers' must list at least one person")


def _check_actionspace(payload: dict[str, Any], errors: list[str]) -> None:
    where = "actionspace.json"
    if _require(payload, "schema_version", str, where, errors) not in (None, SCHEMA_VERSION):
        errors.append(f"{where}: schema_version must be '{SCHEMA_VERSION}'")
    _nonempty_str(payload, "name", where, errors)
    actions = _require(payload, "actions", list, where, errors)
    if actions is None:
        return
    if not actions:
        errors.append(f"{where}: 'actions' must not be empty")
    seen: set[str] = set()
    for index, action in enumerate(actions):
        label = f"{where} actions[{index}]"
        if not isinstance(action, dict):
            errors.append(f"{label}: must be a JSON object")
            continue
        action_id = _nonempty_str(action, "id", label, errors)
        _nonempty_str(action, "type", label, errors)
        _nonempty_str(action, "description", label, errors)
        if action_id:
            if action_id in seen:
                errors.append(f"{where}: duplicate action id '{action_id}'")
            seen.add(action_id)


def _check_actioncost(payload: dict[str, Any], errors: list[str]) -> None:
    where = "actioncost.json"
    if _require(payload, "schema_version", str, where, errors) not in (None, SCHEMA_VERSION):
        errors.append(f"{where}: schema_version must be '{SCHEMA_VERSION}'")
    _nonempty_str(payload, "cost_unit", where, errors)
    has_actions = isinstance(payload.get("actions"), list) and bool(payload["actions"])
    has_costs = isinstance(payload.get("costs"), dict) and bool(payload["costs"])
    if not (has_actions or has_costs):
        errors.append(f"{where}: needs a non-empty 'actions' list or 'costs' object")
    if "budget" in payload and not isinstance(payload["budget"], dict):
        errors.append(f"{where}: 'budget' must be a JSON object")


def _check_readme(bench: Path, errors: list[str]) -> None:
    readme = bench / "README.md"
    if not readme.is_file():
        return  # reported as a missing file
    text = readme.read_text(encoding="utf-8")
    headings = [line.strip() for line in text.splitlines() if line.startswith("#")]
    title = next((h for h in headings if h.startswith("# ")), None)
    if title is None:
        errors.append("README.md: missing a level-1 heading")
    elif re.search(r"\blevel[ _-]?\d", title, flags=re.IGNORECASE):
        errors.append("README.md: the title must name the task, not a level number")
    if not any(h.lower() == SUMMARY_HEADING.lower() for h in headings):
        errors.append(f"README.md: missing the '{SUMMARY_HEADING}' section (see AGENTS.md section 5)")
        return
    section = re.split(rf"(?im)^{re.escape(SUMMARY_HEADING)}\s*$", text, maxsplit=1)[1]
    section = re.split(r"(?m)^#{1,2} ", section, maxsplit=1)[0]
    for row in SUMMARY_ROWS:
        if not re.search(rf"(?im)^\|\s*\*\*{re.escape(row)}\*\*\s*\|", section):
            errors.append(f"README.md: benchmark summary is missing the '{row}' row")


def validate_benchmark(bench: Path) -> list[str]:
    errors: list[str] = []
    name = bench.name
    if not NAME_RE.match(name):
        errors.append(f"folder name '{name}' must be lowercase snake_case")
    if LEVEL_RE.match(name):
        errors.append(f"folder name '{name}' must describe the task, not a level number")

    for filename in ("README.md", *CONTRACT_FILES):
        if not (bench / filename).is_file():
            errors.append(f"missing required file '{filename}'")
    if not any((bench / env_file).is_file() for env_file in ENV_FILES):
        errors.append("missing an environment file: pyproject.toml or requirements.txt")

    payloads: dict[str, dict[str, Any]] = {}
    for filename in CONTRACT_FILES:
        path = bench / filename
        if path.is_file():
            payload = _load_json(path, errors)
            if payload is not None:
                payloads[filename] = payload

    if "benchmark.json" in payloads:
        _check_benchmark_json(bench, payloads["benchmark.json"], errors)
    if "actionspace.json" in payloads:
        _check_actionspace(payloads["actionspace.json"], errors)
    if "actioncost.json" in payloads:
        _check_actioncost(payloads["actioncost.json"], errors)

    # One task_id across all contract files. The solution template may omit it,
    # because some evaluators reject unknown fields.
    task_id = payloads.get("benchmark.json", {}).get("task_id")
    for filename, payload in payloads.items():
        if filename == "benchmark.json":
            continue
        if "task_id" not in payload:
            if filename != "solution_template.json":
                errors.append(f"{filename}: missing required field 'task_id'")
        elif task_id is not None and payload["task_id"] != task_id:
            errors.append(f"{filename}: task_id '{payload['task_id']}' differs from benchmark.json '{task_id}'")

    _check_readme(bench, errors)
    return errors


def validate_repository(benchmarks: list[Path]) -> list[str]:
    """Checks that involve more than one benchmark folder."""
    errors: list[str] = []
    if not benchmarks:
        errors.append("no benchmarks found under benchmarks/steady or benchmarks/dynamic")

    for entry in sorted(BENCHMARKS_DIR.iterdir()) if BENCHMARKS_DIR.is_dir() else []:
        if entry.is_dir() and entry.name not in (*CATEGORIES, TEMPLATE_DIR.name):
            errors.append(f"benchmarks/{entry.name}: unknown category (allowed: {', '.join(CATEGORIES)})")

    seen: dict[str, Path] = {}
    for bench in benchmarks:
        meta_path = bench / "benchmark.json"
        if not meta_path.is_file():
            continue
        try:
            task_id = json.loads(meta_path.read_text(encoding="utf-8")).get("task_id")
        except (ValueError, AttributeError):
            continue
        if isinstance(task_id, str):
            if task_id in seen:
                errors.append(f"task_id '{task_id}' is used by both {_rel(seen[task_id])} and {_rel(bench)}")
            seen[task_id] = bench

    root_readme = REPO_ROOT / "README.md"
    catalog = root_readme.read_text(encoding="utf-8") if root_readme.is_file() else ""
    for bench in benchmarks:
        if f"{_rel(bench)}/" not in catalog and f"{_rel(bench)})" not in catalog:
            errors.append(f"root README.md does not list {_rel(bench)}/ in the benchmark catalog")

    for filename in ("README.md", *CONTRACT_FILES):
        if not (TEMPLATE_DIR / filename).is_file():
            errors.append(f"benchmarks/_template is missing '{filename}'")
    return errors


def _rel(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def _changed_files(base_ref: str) -> list[str] | None:
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", f"{base_ref}...HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None  # unknown: fall back to testing everything
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def ci_matrix(benchmarks: list[Path], changed_from: str | None) -> dict[str, list[dict[str, str]]]:
    """Build the GitHub Actions matrix from each benchmark.json 'tests' block."""
    selected = benchmarks
    if changed_from:
        changed = _changed_files(changed_from)
        if changed is not None and not any(f.startswith(SHARED_PREFIXES) for f in changed):
            selected = [b for b in benchmarks if any(f.startswith(f"{_rel(b)}/") for f in changed)]

    include: list[dict[str, str]] = []
    for bench in selected:
        try:
            meta = json.loads((bench / "benchmark.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        tests = meta.get("tests") or {}
        command = tests.get("command")
        if not command:
            continue
        install = tests.get("install") or (meta.get("environment") or {}).get("install", "")
        for version in tests.get("python") or ["3.11"]:
            include.append({
                "id": meta.get("id", _rel(bench)),
                "path": _rel(bench),
                "python": version,
                "install": install,
                "command": command,
            })
    return {"include": include}


def print_catalog(benchmarks: list[Path]) -> None:
    for bench in benchmarks:
        try:
            meta = json.loads((bench / "benchmark.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print(f"{_rel(bench)}: (no readable benchmark.json)")
            continue
        scoring = meta.get("scoring") or {}
        licensed = ", ".join(meta.get("licensed_software") or []) or "none"
        print(f"{meta.get('id')}  [{meta.get('task_id')}]")
        print(f"    {meta.get('title')}")
        print(f"    metric: {scoring.get('primary_metric')} ({scoring.get('direction')})")
        print(f"    simulator: {(meta.get('simulator') or {}).get('name')}; licensed software: {licensed}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate benchmark folders against AGENTS.md.")
    parser.add_argument("--list", action="store_true", help="Print the benchmark catalog and exit.")
    parser.add_argument("--ci-matrix", action="store_true", help="Print the CI test matrix as JSON and exit.")
    parser.add_argument("--changed-from", metavar="REF", default=None,
                        help="With --ci-matrix: only include benchmarks changed since this git ref.")
    parser.add_argument("--github-output", metavar="FILE", default=None,
                        help="With --ci-matrix: also append 'matrix' and 'has_tests' to this GitHub Actions output file.")
    args = parser.parse_args(argv)

    benchmarks = find_benchmarks()
    if args.list:
        print_catalog(benchmarks)
        return 0
    if args.ci_matrix:
        matrix = ci_matrix(benchmarks, args.changed_from)
        print(json.dumps(matrix))
        if args.github_output:
            with open(args.github_output, "a", encoding="utf-8") as fh:
                fh.write(f"matrix={json.dumps(matrix)}\n")
                fh.write(f"has_tests={'true' if matrix['include'] else 'false'}\n")
        return 0

    failed = 0
    for bench in benchmarks:
        errors = validate_benchmark(bench)
        if errors:
            failed += 1
            print(f"FAIL {_rel(bench)}")
            for error in errors:
                print(f"  - {error}")
        else:
            print(f"ok   {_rel(bench)}")

    repo_errors = validate_repository(benchmarks)
    if repo_errors:
        print("FAIL repository")
        for error in repo_errors:
            print(f"  - {error}")

    if failed or repo_errors:
        print(f"\n{failed} of {len(benchmarks)} benchmark(s) failed; see AGENTS.md for the standard.")
        return 1
    print(f"\nAll {len(benchmarks)} benchmark(s) follow the standard.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
