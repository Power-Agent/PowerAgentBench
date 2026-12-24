import unittest
from unittest.mock import patch

from n2_contingency_search.steady_state_agentic import (
    AgentOutput,
    PFResult,
    SteadyN2ToolServer,
    compute_anytime_risk_metrics,
    score_agent,
)


class TestAnytimeRiskMetrics(unittest.TestCase):
    def setUp(self):
        self.A, self.B, self.C, self.D = (0, 1), (0, 2), (0, 3), (0, 4)
        self.oracle = {
            self.A: 4.0,
            self.B: 3.0,
            self.C: 2.0,
            self.D: 1.0,
        }
        self.dangerous = set(self.oracle)

    def output(self, order, budget=4, values=None, post_validated=None):
        values = self.oracle if values is None else values
        return AgentOutput(
            name="toy",
            validated={c: values[c] for c in order},
            reported=[],
            post_validated={} if post_validated is None else post_validated,
            validation_budget=float(budget),
        )

    def metrics(self, order, budget=4, oracle=None, dangerous=None, values=None, post_validated=None):
        return compute_anytime_risk_metrics(
            self.output(order, budget, values=values, post_validated=post_validated),
            self.oracle if oracle is None else oracle,
            self.dangerous if dangerous is None else dangerous,
        )

    def test_known_early_trajectory(self):
        result = self.metrics([self.A, self.B, self.C, self.D])

        self.assertAlmostEqual(result["anytime_risk_auc"], 0.625)
        self.assertAlmostEqual(result["anytime_risk_at_25"], 0.40)
        self.assertAlmostEqual(result["anytime_risk_at_50"], 0.70)
        self.assertAlmostEqual(result["anytime_risk_at_75"], 0.90)
        self.assertAlmostEqual(result["anytime_risk_at_100"], 1.00)

    def test_fractional_checkpoints_use_interpolation(self):
        result = self.metrics([self.A, self.B, self.C, self.D], budget=10)

        # The discovery curve reaches 0.4 at validation 1 and 0.7 at 2.
        # Exact 25% and 75% budget positions are therefore interpolated.
        self.assertAlmostEqual(result["anytime_risk_at_25"], 0.80)
        self.assertAlmostEqual(result["anytime_risk_at_50"], 1.00)
        self.assertAlmostEqual(result["anytime_risk_at_75"], 1.00)
        self.assertAlmostEqual(result["anytime_risk_at_100"], 1.00)

    def test_small_fractional_budget_positions(self):
        result = self.metrics([self.A, self.B], budget=2)
        self.assertAlmostEqual(result["anytime_risk_at_25"], 0.20)
        self.assertAlmostEqual(result["anytime_risk_at_50"], 0.40)
        self.assertAlmostEqual(result["anytime_risk_at_75"], 0.55)
        self.assertAlmostEqual(result["anytime_risk_at_100"], 0.70)

    def test_early_discovery_beats_late_discovery(self):
        early = self.metrics([self.A, self.B, self.C, self.D])
        late = self.metrics([self.D, self.C, self.B, self.A])

        self.assertAlmostEqual(early["anytime_risk_auc"], 0.625)
        self.assertAlmostEqual(late["anytime_risk_auc"], 0.375)
        self.assertEqual(early["anytime_risk_at_100"], 1.0)
        self.assertEqual(late["anytime_risk_at_100"], 1.0)
        self.assertGreater(early["anytime_risk_auc"], late["anytime_risk_auc"])

    def test_validation_budget_limits_trajectory(self):
        result = self.metrics([self.A, self.B, self.C, self.D], budget=2)
        self.assertAlmostEqual(result["anytime_risk_at_100"], 0.70)

    def test_empty_trajectory_with_positive_budget(self):
        result = self.metrics([], budget=4)
        self.assertTrue(all(value == 0.0 for value in result.values()))

    def test_partially_consumed_budget_holds_final_discovery(self):
        result = self.metrics([self.A], budget=4)
        self.assertAlmostEqual(result["anytime_risk_auc"], 0.35)
        self.assertAlmostEqual(result["anytime_risk_at_100"], 0.40)

    def test_mixed_dangerous_and_nondangerous_validations(self):
        dangerous = {self.A, self.C}
        result = self.metrics([self.B, self.A, self.D, self.C], budget=4, dangerous=dangerous)
        self.assertAlmostEqual(result["anytime_risk_at_25"], 0.0)
        self.assertAlmostEqual(result["anytime_risk_at_50"], 4.0 / 6.0)
        self.assertAlmostEqual(result["anytime_risk_at_100"], 1.0)

    def test_hidden_oracle_weights_are_used(self):
        public_values = {self.A: 100.0, self.B: 1.0, self.C: 1.0, self.D: 1.0}
        hidden_oracle = {self.A: 4.0, self.B: 3.0, self.C: 2.0, self.D: 1.0}
        result = self.metrics(
            [self.B, self.A, self.C, self.D],
            oracle=hidden_oracle,
            values=public_values,
        )
        self.assertAlmostEqual(result["anytime_risk_at_50"], 0.70)
        self.assertAlmostEqual(result["anytime_risk_at_100"], 1.0)

    def test_post_action_validations_do_not_enter_trajectory(self):
        result = self.metrics([self.A], budget=4, post_validated={self.B: 999.0})
        self.assertAlmostEqual(result["anytime_risk_at_100"], 0.40)

    def test_empty_or_zero_risk_cases_return_zero(self):
        no_validation = self.metrics([], budget=0)
        no_danger = self.metrics([self.A], dangerous=set())

        zero_oracle = {self.A: 0.0, self.B: 0.0}
        zero_risk = self.metrics(
            [self.A, self.B],
            budget=2,
            oracle=zero_oracle,
            dangerous={self.A, self.B},
        )

        for result in (no_validation, no_danger, zero_risk):
            self.assertTrue(all(value == 0.0 for value in result.values()))

    def test_metrics_are_bounded(self):
        result = self.metrics([self.B, self.A, self.D, self.C])

        for name, value in result.items():
            with self.subTest(metric=name):
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)


class TestScoreAgentAnytimeRiskIntegration(unittest.TestCase):
    def test_score_agent_exposes_anytime_risk_metrics_and_preserves_existing_fields(self):
        A = (0, 1)
        B = (0, 2)
        C = (0, 3)
        D = (0, 4)

        oracle_values = {A: 4.0, B: 3.0, C: 2.0, D: 1.0}
        output = AgentOutput(
            name="integration",
            validated={A: 4.0, B: 3.0, C: 2.0, D: 1.0},
            reported=[A, B, C, D],
            validation_budget=4.0,
        )

        fake_pf = PFResult(
            feasible=True,
            flows={},
            loading={},
            severity=1.0,
            island_penalty=0.0,
            outage=(),
        )

        with patch(
            "n2_contingency_search.steady_state_agentic.dc_power_flow",
            return_value=fake_pf,
        ):
            result = score_agent(
                original_case=None,
                output=output,
                oracle_values=oracle_values,
                top_m=4,
                danger_threshold=1.0,
            )

        for key in (
            "anytime_risk_auc",
            "anytime_risk_at_25",
            "anytime_risk_at_50",
            "anytime_risk_at_75",
            "anytime_risk_at_100",
        ):
            self.assertIn(key, result)
            self.assertGreaterEqual(result[key], 0.0)
            self.assertLessEqual(result[key], 1.0)

        self.assertAlmostEqual(result["anytime_risk_auc"], 0.625)
        self.assertAlmostEqual(result["anytime_risk_at_100"], 1.0)
        self.assertEqual(result["validated_calls"], 4.0)
        self.assertEqual(result["reported_top20_recall"], 1.0)
        self.assertEqual(result["validated_top20_recall"], 1.0)
        self.assertEqual(result["found_top20_recall"], 1.0)
        self.assertEqual(result["evidence_rate"], 1.0)
        self.assertEqual(result["severity_weighted_false_negative"], 0.0)


class TestConnectivityReport(unittest.TestCase):
    def setUp(self):
        import numpy as np

        from n2_contingency_search.steady_state_agentic import GridCase

        # Triangle with two parallel 0-1 lines and a balanced spur to bus 3.
        self.case = GridCase(
            n_bus=4, from_bus=np.array([0, 0, 1, 2, 2]), to_bus=np.array([1, 1, 2, 0, 3]),
            x=np.ones(5), rating=np.ones(5), load=np.array([0., 1., 0., 0.]),
            gen_buses=np.array([0]), gen_p=np.ones(1), gen_min=np.zeros(1),
            gen_max=np.ones(1), gen_cost=np.ones(1),
        )

    def test_balanced_spur_and_parallel_lines_are_classified_by_topology(self):
        from n2_contingency_search.contingency_coverage import ConnectivityReport

        # The two connected candidates tie. Preserve the oracle's order.
        oracle = {(0, 4): 9., (1, 2): 2., (0, 1): 2.}
        report = ConnectivityReport(self.case, oracle, top_m=1)
        output = AgentOutput("test", {(1, 2): 2.}, [(0, 4)], post_validated={(0, 4): 9.})
        row = report.score(output)
        self.assertEqual(row["connected_candidates"], 2)
        self.assertEqual(row["connected_top_recall"], 1.)
        self.assertEqual(row["islanding_in_global_top"], 1)
        self.assertEqual(row["islanding_top_recall"], 0.)
        self.assertEqual(row["global_top_reported_validated"], 0)

    def test_only_joint_removal_disconnects_bus_two_from_the_triangle(self):
        from n2_contingency_search.contingency_coverage import ConnectivityReport

        oracle = {(0, 4): 9., (2, 3): 8., (0, 1): 2.}
        report = ConnectivityReport(self.case, oracle, top_m=1)
        row = report.score(AgentOutput("test", {(2, 3): 8.}, [(2, 3)]))
        self.assertEqual(row["islanding_candidates"], 2)
        self.assertEqual(row["with_bridge_candidates"], 1)
        self.assertEqual(row["pair_only_candidates"], 1)
        self.assertEqual(row["with_bridge_in_global_top"], 1)
        self.assertEqual(row["pair_only_in_global_top"], 0)
        self.assertEqual(row["pair_only_top_recall"], 1.)
        self.assertEqual(row["islanding_top_recall"], 0.)

    def test_empty_group_and_short_ranking(self):
        from n2_contingency_search.contingency_coverage import ConnectivityReport

        oracle = {(0, 1): 2., (1, 2): 1.}
        report = ConnectivityReport(self.case, oracle, top_m=20)
        row = report.score(AgentOutput("test", {(0, 1): 2.}, [(0, 1), (0, 1)]))
        self.assertEqual(row["connected_top_count"], 2)
        self.assertEqual(row["connected_top_recall"], 0.5)
        self.assertEqual(row["global_top_reported_validated"], 1)
        self.assertIsNone(row["islanding_top_recall"])
        self.assertIsNone(row["with_bridge_top_recall"])
        self.assertIsNone(row["pair_only_top_recall"])
        with self.assertRaises(ValueError):
            ConnectivityReport(self.case, oracle, top_m=0)

    def test_cutoff_bounds_match_all_permutations_with_fixed_hits(self):
        from itertools import permutations
        from n2_contingency_search.contingency_coverage import ConnectivityReport

        fixed = (0, 4)
        tied = [(0, 1), (1, 2), (0, 2)]
        output = AgentOutput("test", {fixed: 8., tied[0]: 3., tied[1]: 3.},
                             [fixed, tied[0], tied[0], tied[2]])
        # The final reported candidate lacks pre-action validation.
        global_hits, connected_hits = set(), set()
        for order in permutations(tied):
            oracle = {fixed: 8., **dict.fromkeys(order, 3.)}
            row = ConnectivityReport(self.case, oracle, top_m=2).score(output)
            global_hits.add(row["global_top_reported_validated"])
            connected_hits.add(row["connected_top_found"])
            self.assertEqual(row["global_top_cutoff_size"], 3)
            self.assertEqual(row["connected_top_cutoff_size"], 3)
            self.assertEqual((row["global_top_reported_validated_min"],
                              row["global_top_reported_validated_max"]), (1, 2))
            self.assertEqual((row["connected_top_found_min"], row["connected_top_found_max"]), (1, 2))
        self.assertEqual(global_hits, {1, 2})
        self.assertEqual(connected_hits, {1, 2})

    def test_bounds_for_empty_group_and_unique_cutoff(self):
        from n2_contingency_search.contingency_coverage import ConnectivityReport

        oracle = {(0, 1): 2., (1, 2): 1.}
        output = AgentOutput("test", {(0, 1): 2.}, [(0, 1)])
        row = ConnectivityReport(self.case, oracle, top_m=20).score(output)
        self.assertEqual(row["global_top_cutoff_size"], 1)
        self.assertEqual((row["global_top_reported_validated_min"],
                          row["global_top_reported_validated_max"]), (1, 1))
        self.assertEqual(row["islanding_top_cutoff_size"], 0)
        self.assertEqual((row["islanding_top_found_min"], row["islanding_top_found_max"]), (0, 0))

    def test_probe_validates_only_its_shortlist(self):
        from n2_contingency_search.contingency_coverage import screen_by_imbalance

        # Removing both paths out of bus 0 isolates the generator.
        self.case.from_bus[1] = 1
        self.case.to_bus[1] = 2
        candidates = [(0, 4), (0, 3)]
        with patch("n2_contingency_search.contingency_coverage.evaluate_contingencies",
                   return_value={(0, 3): 5.}) as evaluate:
            output = screen_by_imbalance(self.case, candidates, budget=1, report_k=1)
        evaluate.assert_called_once_with(self.case, [(0, 3)])
        self.assertEqual(output.reported, [(0, 3)])
        self.assertFalse(screen_by_imbalance(self.case, candidates, 0, 1).validated)


class TestToolServerValidationOrder(unittest.TestCase):
    def test_batches_duplicates_and_budget_truncation_preserve_first_completion_order(self):
        A, B, C, D = (0, 1), (0, 2), (0, 3), (0, 4)
        case = type("Case", (), {"name": "stub", "n_bus": 5, "n_line": 4, "n_gen": 1})()

        values = {A: 4.0, B: 3.0, C: 2.0, D: 1.0}
        candidates = [A, B, C, D]

        with patch(
            "n2_contingency_search.steady_state_agentic.evaluate_contingencies",
            side_effect=lambda _case, selected: {c: values[c] for c in selected},
        ):
            server = SteadyN2ToolServer(case, candidates, validation_budget=3, report_k=3)
            # Deliberately non-sorted order: a sorting/rebuild regression must fail.
            server.execute("validate", {"contingencies": [list(B), list(A)]})
            server.execute("validate", {"contingencies": [list(A), list(C), list(D)]})

        self.assertEqual(list(server.state.validated.keys()), [B, A, C])
        self.assertEqual(server.state.remaining_validations, 0)
        output = AgentOutput(
            name="tool-order",
            validated=server.state.validated,
            reported=[],
            validation_budget=3.0,
        )
        metrics = compute_anytime_risk_metrics(output, values, set(values))
        self.assertAlmostEqual(metrics["anytime_risk_at_100"], 0.90)


if __name__ == "__main__":
    unittest.main()
