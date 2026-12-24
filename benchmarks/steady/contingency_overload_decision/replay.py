"""Run the two public panels end to end. Keep custom curator studies separate."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate import TASK, compare, make_panel, score
from oracle import build_suite, solve
from run_study import run_baseline
import terminal_controls


METHODS = ("empty", "fixed", "intact-dc", "dc", "budgeted")
HOLDOUT = ("case57", "case118")
SEED = "public-decision-replay-v1"
COUNT_FIELDS = (
    "cases", "correct", "overloads", "clear_cases", "abstentions", "missing",
    "missed_overloads", "false_alarms", "correct_flip_pairs", "flip_pairs",
    "correct_stable_pairs", "stable_pairs", "correct_order_pairs", "order_pairs",
    "oracle_unavailable", "unavailable_clear", "unavailable_overload", "unavailable_abstain",
    "unavailable_missing",
)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def replay(output):
    groups = build_suite()
    panels = {}
    for split in ("development", "holdout"):
        panel, key = make_panel(groups, HOLDOUT, split, solve, budget=None, seed=SEED)
        folder = output / split
        folder.mkdir()
        write_json(folder / "public.json", panel)
        write_json(folder / "evaluator-key.json", key)
        summaries, submissions = {}, {}
        for method in METHODS:
            entry = ({"panel_id": panel["panel_id"], "decisions": {}}
                     if method == "empty" else run_baseline(panel, method))
            report = score(key, entry)
            write_json(folder / (method + ".submission.json"), entry)
            write_json(folder / (method + ".score.json"), report)
            summaries[method] = {name: report["metrics"][name] for name in COUNT_FIELDS}
            summaries[method]["recorded_queries"] = report["recorded_queries"]
            submissions[method] = entry
        delta = compare(panel, key, submissions["fixed"], submissions["budgeted"])
        write_json(folder / "fixed-vs-budgeted.json", delta)
        panels[split] = {"networks": key["networks"], "ac_budget": panel["budget"],
                         "methods": summaries}
    result = {"task_id": TASK, "generated_by": "python replay.py --out FRESH_DIRECTORY",
              "holdout_networks": list(HOLDOUT), "public_replay_seed": SEED,
              "do_nothing": "empty", "panels": panels}
    write_json(output / "baseline_summary.json", result)
    terminal_panel, terminal_key = terminal_controls.prepare()
    folder = output / "terminal-controls"
    folder.mkdir()
    write_json(folder / "public.json", terminal_panel)
    write_json(folder / "key.json", terminal_key)
    write_json(folder / "end-rules.json", terminal_controls.compare_end_rules(terminal_key))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New directory for calibration inputs, scores and case replays")
    parser.add_argument("--check", type=Path, help="Compare all integer counts against a published summary")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        dest = args.out or Path(tmp) / "public-replay"
        dest.mkdir(parents=True, exist_ok=False)
        measured = replay(dest)
        if args.check and measured != json.loads(args.check.read_text(encoding="utf-8")):
            raise SystemExit("Replay differs from the published summary")
        for split, p in measured["panels"].items():
            print(split, " | ".join(f"{m}: {s['correct_flip_pairs']}/{s['flip_pairs']} flips"
                                    for m, s in p["methods"].items()))
        if args.out:
            print("Replay files:", dest)
