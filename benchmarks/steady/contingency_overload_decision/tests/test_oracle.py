"""Source-equation, benchmark-intervention and negative controls for the AC labels."""
import math
import unittest
import warnings
from collections import defaultdict
from copy import deepcopy

import numpy as np
from scipy.sparse.linalg import MatrixRankWarning

from oracle import AUDIT_TOL_PU, _case_and_monitor, _native, _source_audit, build_suite, intact, solve


class OracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = build_suite()
        cls.example = cls.suite[0]["base"]

    def test_all_public_cases_label_and_health(self):
        outcomes = defaultdict(list)
        for group in self.suite:
            with self.subTest(network=group["network"], rows=group["base"]["outage_rows"]):
                output = {key: solve(group[key]) for key in ("base", "changed", "permuted")}
                a, b, swapped = (output[k] for k in ("base", "changed", "permuted"))
                outcomes[group["network"]].append((a["overload"], b["overload"]))
                for key in ("base", "changed"):
                    before = intact(group[key])
                    self.assertGreater(before["margin_mva"], 1)
                    self.assertLess(max(before["limit_excess"].values()), 1e-5)
                for r in output.values():
                    self.assertGreater(abs(r["margin_mva"]), 1)
                    self.assertLess(max(v for k,v in r["limit_excess"].items() if k != "rating_mva"), 1e-5)
                    self.assertLess(r["max_nodal_residual_pu"], AUDIT_TOL_PU)
                    self.assertAlmostEqual(r["max_terminal_mva"],
                        max(math.hypot(r["p_from_mw"],r["q_from_mvar"]),
                            math.hypot(r["p_to_mw"],r["q_to_mvar"])), places=10)
                self.assertEqual(b["overload"], swapped["overload"])
                for field in ("p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar"):
                    self.assertAlmostEqual(b[field], swapped[field], places=6)
        self.assertEqual(set(outcomes), {"case14", "case30", "case57", "case118"})
        for labels in outcomes.values():
            self.assertCountEqual(labels, [(False, True), (True, False), (True, True), (False, False)])

    def test_redispatch_keeps_inputs_fixed(self):
        for group in self.suite:
            a, b, swapped = (group[k] for k in ("base", "changed", "permuted"))
            self.assertEqual({k:v for k,v in a.items() if k != "gen"},
                             {k:v for k,v in b.items() if k != "gen"})
            self.assertEqual(b["gen"][::-1],swapped["gen"])
            delta = np.array(b["gen"]) - np.array(a["gen"])
            self.assertTrue(np.any(delta[:,1] != 0))
            self.assertAlmostEqual(delta[:,1].sum(), 0)
            self.assertEqual(np.count_nonzero(delta), 2)
            self.assertTrue(np.all(delta[:, np.arange(delta.shape[1]) != 1] == 0))
            ref_bus, = [r[0] for r in a["bus"] if r[1] == 3]
            self.assertTrue(all(r[0] != ref_bus for d,r in zip(delta[:,1],a["gen"],strict=True) if d != 0))
            for r in b["gen"]:
                self.assertLessEqual(r[9], r[1]+1e-8)
                self.assertGreaterEqual(r[8], r[1]-1e-8)

    def test_reject_invalid_row_and_rating(self):
        for rows, monitor, limit in (([1,1],2,10), ([1,2],1,10), ([-1,2],0,10),
                                     ([1,2],0,float("nan")), ([1,2],0,0), ([1.5,2],0,10),
                                     ([1,2],False,10), ([1,2],999,10)):
            c = dict(self.example, outage_rows=rows, monitor_row=monitor, limit_mva=limit)
            with self.subTest(rows=rows,monitor=monitor,limit=limit), self.assertRaises(ValueError):
                solve(c)
        with self.assertRaisesRegex(ValueError, "RATE_A"):
            solve(dict(self.example, limit_mva=self.example["limit_mva"]+1))

    def test_topology_and_nonfinite_inputs(self):
        for problem in ("disconnect", "bus", "generator", "nan", "offline", "slack"):
            c = deepcopy(self.example)
            if problem == "disconnect":
                # Insert a disconnected demand-only bus.
                row = c["bus"][-1].copy()
                row[0], row[1] = 9123, 1
                c["bus"].append(row)
            if problem == "bus":
                c["bus"][1][0] = c["bus"][0][0]
            if problem == "generator":
                c["gen"][0][0] = 9876
            if problem == "nan":
                c["bus"][0][2] = float("nan")
            if problem == "offline":
                c["branch"][c["outage_rows"][0]][10] = 0
            if problem == "slack":
                for row in c["bus"]:
                    if row[1] == 3:
                        row[1] = 2
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                solve(c)

    def test_mutated_source_or_result_fails_independent_reconstruction(self):
        original, _ = _case_and_monitor(self.example, True)
        state = _native(original)
        _source_audit(original, state)
        for problem in ("terminal", "injection", "shunt", "tap", "phase"):
            src, altered = deepcopy(original), deepcopy(state)
            i = self.example["monitor_row"]
            if problem == "terminal":
                altered["branch"][i, [13,15]] = altered["branch"][i, [15,13]]
            if problem == "injection":
                altered["gen"][0,2] += 3
            if problem == "shunt":
                src["bus"][0,5] += 2
            if problem == "tap":
                src["branch"][i,8] = 1.01
            if problem == "phase":
                src["branch"][i,9] += 2
            with self.subTest(problem=problem), self.assertRaisesRegex(ValueError,"reconstruction"):
                _source_audit(src, altered)

    def test_nonconvergence_is_not_a_negative_alarm(self):
        case = deepcopy(self.example)
        for row in case["bus"]:
            row[2] *= 1000
        with warnings.catch_warnings(), self.assertRaisesRegex(ValueError, "converged"):
            warnings.simplefilter("ignore", MatrixRankWarning)
            solve(case)

    def test_zero_vs_exact_exceedance(self):
        original = deepcopy(self.example)
        result = solve(original)
        limit = result["max_terminal_mva"]
        for bound, expected in ((limit,False), (limit-1,True), (limit+1,False)):
            c = deepcopy(original)
            c["branch"][c["monitor_row"]][5] = c["limit_mva"] = bound
            self.assertEqual(solve(c)["overload"], expected)


if __name__ == "__main__":
    unittest.main()
