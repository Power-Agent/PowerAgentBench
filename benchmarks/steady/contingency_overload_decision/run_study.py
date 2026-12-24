"""Prepare, run and score the paired AC line-decision benchmark."""
import argparse
import contextlib
import io
import json
import math
import subprocess
from pathlib import Path

from evaluate import (
    check_panel,
    compare,
    distinct_members,
    inspect_cases,
    make_panel,
    read_json,
    reject_constant,
    score,
    validate_decisions,
)


def dc_screen(case, intact=False):
    """MW-only lossless DC screen. Compare |MW| to the supplied MVA rating."""
    import numpy as np
    from pypower.api import ppoption, rundcpf

    # PYPOWER writes its formatted report even with RETURN_ONLY on certain releases.
    network = {k: np.array(case[k], dtype=float, copy=True) for k in ("bus", "branch", "gen")}
    network.update({"version": "2", "baseMVA": case["baseMVA"]})
    if not intact:
        network["branch"][case["outage_rows"], 10] = 0
    with contextlib.redirect_stdout(io.StringIO()):
        result, success = rundcpf(network, ppoption(VERBOSE=0, OUT_ALL=0))
    if not success:
        return None
    row = result["branch"][case["monitor_row"]]
    loading = max(abs(float(row[13])), abs(float(row[15])))
    return loading if math.isfinite(loading) else None


def screen_panel(panel, method):
    check_panel(panel)
    decisions, uncertainty = {}, []
    for row in panel["cases"]:
        i, case = row["id"], row["input"]
        if method == "fixed":
            decisions[i] = "clear"
            continue
        try:
            mw = dc_screen(case, intact=method == "intact-dc")
        except (ValueError, ArithmeticError, RuntimeError):
            mw = None
        if mw is None:
            decisions[i] = "abstain"
            distance = -1.0
        else:
            decisions[i] = "overload" if mw > case["limit_mva"] else "clear"
            distance = abs(mw / case["limit_mva"] - 1)
        uncertainty.append((distance, i))
    queries = [i for distance, i in sorted(uncertainty)[:panel["budget"]]] if method == "budgeted" else []
    return decisions, queries


def solver(case):
    import oracle
    return oracle.solve(case)


def intact_solver(case):
    import oracle
    return oracle.intact(case)


def run_baseline(panel, method, solve_fn=solver):
    decisions, queries = screen_panel(panel, method)
    observed = inspect_cases(panel, queries, solve_fn)
    for i, row in observed.items():
        if row["status"] == "ok":
            decisions[i] = "overload" if row["overload"] else "clear"
        else:
            decisions[i] = "abstain"
    return {"panel_id": panel["panel_id"], "decisions": decisions, "observations": observed}


def program_turn(argv, message, timeout):
    """Only run an agent executable chosen by the operator. One JSON response per turn."""
    proc = subprocess.run(argv, input=json.dumps(message, allow_nan=False), capture_output=True,
                          timeout=timeout, encoding="utf-8", check=False)
    if proc.returncode:
        raise ValueError(f"Agent failed during {message['phase']} with exit code {proc.returncode}")
    reply = json.loads(proc.stdout, object_pairs_hook=distinct_members, parse_constant=reject_constant)
    if not isinstance(reply, dict):
        raise TypeError("Agent response must be a JSON object")
    return reply


def run_agent(panel, argv, timeout=120, turn=program_turn, solve_fn=solver):
    check_panel(panel)
    if not argv or timeout <= 0:
        raise ValueError("Supply an agent program and a positive per-turn timeout")
    first = turn(argv, {"phase": "choose", "panel": panel}, timeout)
    if set(first) != {"queries"}:
        raise ValueError("choose requires only queries")
    observations = inspect_cases(panel, first["queries"], solve_fn)
    second = turn(argv, {"phase": "decide", "panel": panel, "observations": observations}, timeout)
    if set(second) != {"decisions"}:
        raise ValueError("decide requires only decisions")
    decisions = second["decisions"]
    validate_decisions(decisions, {r["id"] for r in panel["cases"]})
    return {"panel_id": panel["panel_id"], "decisions": decisions, "observations": observations}


def write_new(path, value):
    """Never overwrite earlier measurements. Encode first so serialization cannot truncate a file."""
    raw = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    with Path(path).open("x", encoding="utf-8") as file:
        file.write(raw)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action", required=True)
    prep = cmds.add_parser("prepare", help="Run on the evaluator machine; distribute only the public panel")
    prep.add_argument("--public", required=True, type=Path)
    prep.add_argument("--key", required=True, type=Path)
    prep.add_argument("--split", choices=("development", "holdout"), default="holdout")
    prep.add_argument("--holdout", nargs="+", required=True, help="Entire network families to hold out")
    prep.add_argument("--suite", type=Path, help="Curator-supplied private list of network groups")
    prep.add_argument("--seed", help="Public replay only. Omit on a private run for fresh case IDs")
    prep.add_argument("--budget", type=int, help="Panel-wide AC query budget; defaults to one per trio")
    baseline = cmds.add_parser("baseline", help="Run a scripted baseline on public inputs")
    baseline.add_argument("--method", choices=("fixed", "intact-dc", "dc", "budgeted"), required=True)
    external = cmds.add_parser("agent", help="Two JSON turns over stdin/stdout to a trusted agent executable")
    external.add_argument("--timeout", type=float, default=120)
    external.add_argument("program", nargs=argparse.REMAINDER, help="-- PROGRAM [ARGS...]")
    scoring = cmds.add_parser("score", help="Evaluator-only scoring")
    scoring.add_argument("--key", type=Path, required=True)
    scoring.add_argument("--submission", type=Path, required=True)
    comparison = cmds.add_parser("compare", help="Evaluator-only comparison; outputs replay cases")
    comparison.add_argument("--key", type=Path, required=True)
    comparison.add_argument("--before", type=Path, required=True)
    comparison.add_argument("--after", type=Path, required=True)
    for sub in (baseline, external, comparison):
        sub.add_argument("--public", type=Path, required=True)
    for sub in (baseline, external, scoring, comparison):
        sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "prepare":
        if args.public.resolve() == args.key.resolve() or args.public.exists() or args.key.exists():
            raise ValueError("Provide separate, new public panel and private key paths")
        if args.suite:
            groups = read_json(args.suite)
            if not isinstance(groups, list):
                raise ValueError("--suite expects a JSON list of network groups")
        else:
            import oracle
            groups = oracle.build_suite()
        panel, key = make_panel(groups, args.holdout, args.split, solver, args.budget, args.seed,
                                intact_solver=intact_solver if args.suite else None)
        write_new(args.key, key)
        try:
            write_new(args.public, panel)
        except Exception:
            args.key.unlink()
            raise
        print(f"Prepared {len(panel['cases'])} cases in the {key['split']} split; AC budget {panel['budget']}.")
        return
    if args.action == "baseline":
        result = run_baseline(read_json(args.public), args.method)
    elif args.action == "agent":
        prog = args.program[1:] if args.program[:1] == ["--"] else args.program
        result = run_agent(read_json(args.public), prog, args.timeout)
    elif args.action == "score":
        result = score(read_json(args.key), read_json(args.submission))
    else:
        result = compare(read_json(args.public), read_json(args.key),
                         read_json(args.before), read_json(args.after))
    write_new(args.output, result)


if __name__ == "__main__":
    main()
