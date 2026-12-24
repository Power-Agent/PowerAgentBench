import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluate import (
    check_panel,
    compare,
    digest,
    inspect_cases,
    make_panel,
    public_case,
    read_json,
    score,
)
from run_study import main, run_agent, run_baseline, write_new


def a_case(nbus, pg):
    return {"baseMVA": 100, "bus": [[i, 3 if i == 3 else 1] + [0] * 11 for i in range(1, nbus + 1)],
            "gen": [[1, pg, 0, 15, -15, 1, 100, 1, 100, 0],
                    [2, 100 - pg, 0, 15, -15, 1, 100, 1, 100, 0]],
            "branch": [[1, 2, .1, .2, 0, 50, 50, 50, 0, 0, 1, -360, 360, 1e6],
                       [2, 3, .1, .2, 0, 50, 50, 50, 0, 0, 1, -360, 360, 1e6],
                       [3, 1, .1, .2, 0, 50, 50, 50, 0, 0, 1, -360, 360, 1e6]],
            "outage_rows": [0, 1], "monitor_row": 2, "limit_mva": 50.0,
            "reference_solution": "must not be exported"}


def group(name, nbus, base, changed):
    revised = a_case(nbus, changed)
    order = copy.deepcopy(revised)
    order["gen"].reverse()
    return {"network": name, "base": a_case(nbus, base), "changed": revised, "permuted": order,
            "curator_comments": "confidential"}


def synthetic_solver(case):
    mw = next(row[1] for row in case["gen"] if row[0] == 1)
    return {"max_terminal_mva": float(mw), "overload": mw > 50}


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.groups = [group("dev", 9, 43, 71), group("hidden", 14, 38, 81),
                       group("hidden", 14, 72, 70)]
        self.panel, self.key = make_panel(self.groups, ["hidden"], "holdout", synthetic_solver, seed="demo")
        self.oracle = {i: "overload" if row["overload"] else "clear" for i, row in self.key["truth"].items()}

    def submission(self, mapping):
        return {"panel_id": self.panel["panel_id"], "decisions": mapping}

    def test_whole_network_split_random_ids_and_public_fields(self):
        panel = self.panel
        self.assertEqual(len(panel["cases"]), 6)
        self.assertEqual(panel["budget"], 2)
        self.assertEqual(self.key["networks"], ["hidden"])
        self.assertEqual([r["id"] for r in panel["cases"]], sorted(self.oracle))
        self.assertEqual(set(panel), {"task", "cases", "budget", "panel_id"})
        s = json.dumps(panel)
        for secret in ("curator_comments", "reference_solution", "permuted", "hidden", "max_terminal_mva", "1000000"):
            self.assertNotIn(secret, s)
        second, _ = make_panel(self.groups, ["hidden"], "holdout", synthetic_solver, seed="demo")
        self.assertEqual(panel, second)
        a, _ = make_panel(self.groups, ["hidden"], "holdout", synthetic_solver)
        b, _ = make_panel(self.groups, ["hidden"], "holdout", synthetic_solver)
        self.assertNotEqual(a["panel_id"], b["panel_id"])
        development, key = make_panel(self.groups, ["hidden"], "development", synthetic_solver)
        self.assertEqual(key["networks"], ["dev"])
        self.assertEqual(len(development["cases"]), 3)

    def test_primary_flip_controls_and_false_alarm_metrics(self):
        good = score(self.key, self.submission(self.oracle))
        m = good["metrics"]
        self.assertEqual((m["correct_flip_rate"], m["correct_stable_rate"], m["correct_order_rate"]), (1, 1, 1))
        self.assertEqual(m["cases"], 6)
        wrong = {i: "clear" for i in self.oracle}
        pair = self.key["pairs"][0]
        wrong[pair["base"]] = "overload"
        wrong[pair["permuted"]] = "abstain"
        del wrong[pair["changed"]]
        m = score(self.key, self.submission(wrong))["metrics"]
        self.assertEqual((m["correct_flip_pairs"], m["correct_stable_pairs"], m["correct_order_pairs"]), (0, 0, 0))
        self.assertEqual((m["missed_overloads"], m["false_alarms"], m["abstentions"], m["missing"]), (3, 1, 1, 1))
        self.assertEqual(m["coverage"], 4/6)
        self.assertEqual(m["order_consistent_pairs"], 1)  # includes the pair that is consistently wrong
        self.assertEqual(m["correct_order_pairs"], 0)

    def test_unavailable_oracle_retains_cases_and_indeterminate_rates(self):
        def divergent(case):
            raise ValueError("native divergence")
        panel, key = make_panel(self.groups, ["hidden"], "holdout", divergent)
        res = score(key, {"panel_id": panel["panel_id"], "decisions": {}})["metrics"]
        self.assertEqual((res["cases"], res["oracle_unavailable"], res["unassessed_order_pairs"]), (6, 6, 2))
        self.assertIsNone(res["correct_flip_rate"])
        self.assertIsNone(res["coverage"])

    def test_exact_budget_cannot_be_reused_with_unearned_observations(self):
        ids = list(self.oracle)
        observed = inspect_cases(self.panel, ids[:2], synthetic_solver)
        sub = self.submission(self.oracle)
        sub["observations"] = observed
        self.assertEqual(score(self.key, sub)["recorded_queries"], 2)
        sub["observations"][ids[0]]["max_terminal_mva"] += 1
        with self.assertRaises(ValueError): score(self.key, sub)
        for queries in ([ids[0], ids[0]], ids[:3], ["unknown"], ids[0]):
            with self.subTest(queries=queries), self.assertRaises(ValueError):
                inspect_cases(self.panel, queries, synthetic_solver)

    def test_malformed_sources_or_labels_rejected(self):
        bad = copy.deepcopy(self.groups)
        bad[1]["permuted"]["gen"][0][1] += 1
        with self.assertRaises(ValueError): make_panel(bad, ["hidden"], "holdout", synthetic_solver)
        with self.assertRaises(ValueError): make_panel(self.groups, ["absent"], "holdout", synthetic_solver)
        with self.assertRaises(ValueError): make_panel(self.groups, ["hidden"], "holdout", synthetic_solver, budget=7)
        wrong_alias = copy.deepcopy(self.groups)
        wrong_alias.append({**self.groups[0], "network": "hidden"})
        with self.assertRaises(ValueError): make_panel(wrong_alias, ["hidden"], "holdout", synthetic_solver)
        for column in ("bus", "gen"):
            invalid = copy.deepcopy(self.groups)
            invalid[1]["changed"][column][0][2] += 1
            invalid[1]["permuted"] = copy.deepcopy(invalid[1]["changed"])
            invalid[1]["permuted"]["gen"].reverse()
            with self.assertRaises(ValueError): make_panel(invalid, ["hidden"], "holdout", synthetic_solver)
        wrong = self.submission({next(iter(self.oracle)): "YES"})
        with self.assertRaises(ValueError): score(self.key, wrong)
        with self.assertRaises(ValueError): score(self.key, self.submission({"unknown": "clear"}))
        wrong = self.submission(self.oracle)
        wrong["panel_id"] = "bad"
        with self.assertRaises(ValueError): score(self.key, wrong)
        tampered = copy.deepcopy(self.panel)
        tampered["budget"] += 1
        with self.assertRaises(ValueError): check_panel(tampered)
        bad_case = copy.deepcopy(self.panel["cases"][0]["input"])
        bad_case["monitor_row"] = bad_case["outage_rows"][0]
        with self.assertRaises(ValueError): public_case(bad_case)

    def test_agent_receives_only_public_input_and_its_queries(self):
        calls = []
        first = self.panel["cases"][0]["id"]
        def turn(argv, message, timeout):
            calls.append(message)
            self.assertNotIn("truth", message)
            self.assertNotIn("pairs", message)
            if message["phase"] == "choose":
                return {"queries": [first]}
            return {"decisions": {first: self.oracle[first]}}
        result = run_agent(self.panel, ["example"], turn=turn, solve_fn=synthetic_solver)
        self.assertEqual([t["phase"] for t in calls], ["choose", "decide"])
        self.assertEqual(set(calls[1]["observations"]), {first})
        self.assertEqual(score(self.key, result)["metrics"]["missing"], 5)
        with self.assertRaises(ValueError):
            run_agent(self.panel, ["example"], turn=lambda *_: {"queries": list(self.oracle)}, solve_fn=synthetic_solver)

    def test_regression_replays_and_repaired_decisions(self):
        a, b = dict(self.oracle), dict(self.oracle)
        ia, ib = list(self.oracle)[:2]
        a[ia] = "abstain"
        del b[ib]
        delta = compare(self.panel, self.key, self.submission(a), self.submission(b))
        self.assertEqual({r["classification"] for r in delta["changes"]}, {"regression", "improvement"})
        for row in delta["changes"]:
            self.assertEqual(digest(row["input"]), row["input_sha256"])
        self.assertEqual(compare(self.panel, self.key, self.submission(a), self.submission(a))["changes"], [])

    def test_subprocess_adapter_and_cli_external_curator_replay(self):
        # Real stdin/stdout processes; no agent API provider or credentials needed by this contract fixture.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proc = root / "static_agent.py"
            proc.write_text("import json,sys\nr=json.load(sys.stdin)\n"
                            "print(json.dumps({'queries':[]} if r['phase']=='choose' else "
                            "{'decisions':{i['id']:'clear' for i in r['panel']['cases']}}))\n")
            suite, panel, key, sub, out, delta = (root / f"{s}.json" for s in ("suite","public","key","sub","out","delta"))
            write_new(suite, self.groups)
            with patch("run_study.solver", synthetic_solver), patch("sys.stdout", new_callable=io.StringIO):
                main(["prepare","--suite",str(suite),"--public",str(panel),"--key",str(key),
                      "--holdout","hidden","--seed","demo"])
            main(["agent","--public",str(panel),"--output",str(sub),"--",sys.executable,str(proc)])
            main(["score","--key",str(key),"--submission",str(sub),"--output",str(out)])
            self.assertEqual(read_json(out)["metrics"]["coverage"], 1.0)
            main(["compare","--public",str(panel),"--key",str(key),"--before",str(sub),"--after",str(sub),
                  "--output",str(delta)])
            self.assertEqual(read_json(delta)["changes"], [])
            with self.assertRaises(FileExistsError): write_new(out, {})
            sub.write_text('{"decisions":{},"decisions":{}}')
            with self.assertRaises(ValueError): read_json(sub)

    def test_budgeted_baseline_selects_nearest_rating_and_missing_estimates(self):
        with patch("run_study.dc_screen", side_effect=[49, 10, None, 99, 90, 80]):
            answer = run_baseline(self.panel, "budgeted", synthetic_solver)
        ids = [r["id"] for r in self.panel["cases"]]
        self.assertEqual(set(answer["observations"]), {ids[0], ids[2]})
        self.assertEqual(answer["decisions"][ids[2]], self.oracle[ids[2]])


if __name__ == "__main__":
    unittest.main()
