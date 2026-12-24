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


def external_groups():
    from oracle import build_suite

    groups = build_suite()
    return [groups[0], next(g for g in groups if g["network"] == "case30")]


def measured(case, loading=20):
    return {"max_terminal_mva": loading, "overload": loading > case["limit_mva"],
            "p_from_mw": loading, "q_from_mvar": 0, "p_to_mw": -loading, "q_to_mvar": 0,
            "max_nodal_residual_pu": 0, "max_terminal_reconstruction_mva": 0,
            "limit_excess": dict.fromkeys(("voltage_pu", "generation_mw", "generation_mvar",
                                           "rating_mva", "other_rating_mva", "angle_deg"), 0)}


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
        self.assertEqual(res["unavailable_missing"], 6)

    def test_decisions_on_unavailable_rows_are_visible_but_ungraded(self):
        def partial_solver(case):
            measured = synthetic_solver(case)
            if measured["max_terminal_mva"] != 81:
                raise ValueError("no reference measurement")
            return measured

        panel, key = make_panel(self.groups, ["hidden"], "holdout", partial_solver, seed="partial")
        unavailable = [i for i, row in key["truth"].items() if row["status"] == "unavailable"]
        assessed = [i for i in key["truth"] if i not in unavailable]
        self.assertEqual((len(unavailable), len(assessed)), (4, 2))
        decisions = {assessed[0]: "overload", assessed[1]: "clear"}
        unchanged = score(key, {"panel_id": panel["panel_id"], "decisions": decisions})["metrics"]
        decisions.update(zip(unavailable[:3], ("clear", "overload", "abstain")))
        result = score(key, {"panel_id": panel["panel_id"], "decisions": decisions})
        counts = result["metrics"]
        self.assertEqual(result["by_network"]["hidden"], counts)
        for choice in ("clear", "overload", "abstain", "missing"):
            self.assertEqual(counts["unavailable_" + choice], 1)
        self.assertEqual(counts["oracle_unavailable"], 4)
        self.assertEqual(counts["accuracy_over_all_assessed"], 0.5)
        for field in unchanged:
            if not field.startswith("unavailable_"):
                self.assertEqual(counts[field], unchanged[field], field)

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
                            "if r['phase']=='decide': assert len(r['observations']) == 1\n"
                            "print(json.dumps({'queries':[r['panel']['cases'][0]['id']]} if r['phase']=='choose' else "
                            "{'decisions':{i['id']:'clear' for i in r['panel']['cases']}}))\n")
            suite, panel, key, sub, out, delta = (root / f"{s}.json" for s in ("suite","public","key","sub","out","delta"))
            groups = external_groups()
            write_new(suite, groups)
            with patch("sys.stdout", new_callable=io.StringIO):
                main(["prepare","--suite",str(suite),"--public",str(panel),"--key",str(key),
                      "--holdout","case14","--seed","demo"])
            for row in read_json(panel)["cases"]:
                net = row["input"]
                ref, = [b[0] for b in net["bus"] if b[1] == 3]
                self.assertEqual([g[1] for g in net["gen"] if g[0] == ref and g[7] > 0], [0])
            self.assertNotEqual(groups[0]["base"]["gen"][0][1], 0)
            main(["agent","--public",str(panel),"--output",str(sub),"--",sys.executable,str(proc)])
            main(["score","--key",str(key),"--submission",str(sub),"--output",str(out)])
            self.assertEqual(read_json(out)["metrics"]["coverage"], 1.0)
            self.assertEqual(read_json(out)["recorded_queries"], 1)
            main(["compare","--public",str(panel),"--key",str(key),"--before",str(sub),"--after",str(sub),
                  "--output",str(delta)])
            self.assertEqual(read_json(delta)["changes"], [])
            with self.assertRaises(FileExistsError): write_new(out, {})
            sub.write_text('{"decisions":{},"decisions":{}}')
            with self.assertRaises(ValueError): read_json(sub)

    def test_external_sources_reject_solved_starts_slack_ambiguity_or_out_of_bounds_schedules(self):
        for field, index, value in (("bus", 7, 1.03), ("bus", 8, -5), ("gen", 2, 12)):
            groups = external_groups()
            groups[0]["base"][field][0][index] = value
            with self.subTest(field=field, index=index), self.assertRaisesRegex(ValueError, "base source input.*flat"):
                make_panel(groups, ["case14"], "holdout", measured, intact_solver=measured)
        for role in ("base", "changed"):
            groups = external_groups()
            gen = groups[0][role]["gen"][1]
            gen[1] = gen[8] + 1
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, f"{role} source input.*MW limits"):
                make_panel(groups, ["case14"], "holdout", measured, intact_solver=measured)
        groups = external_groups()
        groups[0]["base"]["gen"].append(groups[0]["base"]["gen"][0].copy())
        with self.assertRaisesRegex(ValueError, "single online reference"):
            make_panel(groups, ["case14"], "holdout", measured, intact_solver=measured)

    def test_external_qualification_identifies_measurement_phase_and_rejects_bad_health(self):
        groups = external_groups()
        def diverges(case):
            raise ValueError("did not converge")
        def other_limit(case):
            result = measured(case)
            result["limit_excess"]["other_rating_mva"] = 2
            return result
        for phase, bad, issue in (("intact", diverges, "did not converge"),
                                  ("post-outage", lambda c: {}, "max_terminal_mva"),
                                  ("intact", lambda c: measured(c, c["limit_mva"] + 3), "margin"),
                                  ("post-outage", lambda c: measured(c, c["limit_mva"] + 1), "margin"),
                                  ("post-outage", other_limit, "other_rating_mva")):
            intact, post = (bad, measured) if phase == "intact" else (measured, bad)
            with self.subTest(phase=phase, issue=issue), self.assertRaisesRegex(ValueError, f"base {phase} qualification.*{issue}"):
                make_panel(groups, ["case14"], "holdout", post, intact_solver=intact)

    def test_external_control_checks_oriented_terminals_in_both_stages(self):
        groups = external_groups()
        first_bus = groups[0]["changed"]["gen"][0][0]
        def reversed_terminal(case):
            result = measured(case)
            if case["gen"][0][0] != first_bus:
                result["q_to_mvar"], result["p_to_mw"] = 20, 0
            return result
        for phase in ("intact", "post-outage"):
            intact, post = (reversed_terminal, measured) if phase == "intact" else (measured, reversed_terminal)
            with self.subTest(phase=phase), self.assertRaisesRegex(ValueError, f"{phase} permutation control.*p_to_mw"):
                make_panel(groups, ["case14"], "holdout", post, intact_solver=intact)

    def test_failed_external_intake_publishes_neither_key_nor_panel(self):
        groups = external_groups()
        for role in ("base", "changed", "permuted"):
            case = groups[0][role]
            case["limit_mva"] = 0.25
            case["branch"][case["monitor_row"]][5] = 0.25
        with tempfile.TemporaryDirectory() as tmp:
            suite, panel, key = (Path(tmp)/name for name in ("suite.json", "public.json", "key.json"))
            write_new(suite, groups)
            with self.assertRaisesRegex(ValueError, "case14.*base intact qualification.*margin"):
                main(["prepare", "--suite", str(suite), "--holdout", "case14", "--public", str(panel), "--key", str(key)])
            self.assertFalse(panel.exists())
            self.assertFalse(key.exists())

    def test_budgeted_baseline_selects_nearest_rating_and_missing_estimates(self):
        with patch("run_study.dc_screen", side_effect=[49, 10, None, 99, 90, 80]):
            answer = run_baseline(self.panel, "budgeted", synthetic_solver)
        ids = [r["id"] for r in self.panel["cases"]]
        self.assertEqual(set(answer["observations"]), {ids[0], ids[2]})
        self.assertEqual(answer["decisions"][ids[2]], self.oracle[ids[2]])


if __name__ == "__main__":
    unittest.main()
