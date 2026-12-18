import unittest
from unittest.mock import patch

import numpy as np
import pypsa

from n2_contingency_search.steady_state_agentic import (
    DEFAULT_CASE39_NETWORK_FILE,
    AgentOutput,
    PFResult,
    SteadyN2ToolServer,
    _balance_dispatch,
    _pypsa_case_to_gridcase,
    compute_anytime_risk_metrics,
    contingency_space,
    dc_power_flow,
    make_n2_case,
    make_synthetic_case,
    score_agent,
)


class TestCase39BranchModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.network = pypsa.Network(DEFAULT_CASE39_NETWORK_FILE)

    def test_flows_match_pypsa_with_the_same_injections(self):
        network = self.network.copy()
        case = _pypsa_case_to_gridcase(network, "case39", branch_model="pypsa_lpf")
        # Balance at GridCase's bus 0 before PyPSA can assign the mismatch to G0.
        network.add("Load", "balance", bus=case.bus_names[case.slack],
                    p_set=case.gen_p.sum() - case.load.sum())
        for lines in ((), ("L7",), ("L7", "L12")):
            with self.subTest(lines=lines):
                trial = network.copy()
                outage = [case.branch_names.index(f"line:{name}") for name in lines]
                for name in lines:
                    trial.remove("Line", name)
                trial.lpf()
                np.testing.assert_allclose(trial.buses_t.p.iloc[0], case.base_injection, atol=1e-8, rtol=0)
                reference = np.r_[trial.lines_t.p0.iloc[0], trial.transformers_t.p0.iloc[0]]
                flows = dc_power_flow(case, outage).flows
                np.testing.assert_allclose(np.delete(flows, outage), reference, atol=1e-8, rtol=0)

    def test_matched_cases_share_dispatch_and_island_penalties(self):
        with patch("pypsa.Network", side_effect=lambda path: self.network.copy()):
            control = make_n2_case("case39-control", 1000)
            effective = make_n2_case("case39-lpf", 1000)
        self.assertFalse(np.array_equal(control.x, effective.x))
        np.testing.assert_array_equal(control.gen_p, effective.gen_p)
        np.testing.assert_array_equal(control.load, effective.load)
        self.assertAlmostEqual(control.gen_p.sum(), control.load.sum())
        self.assertTrue(np.all(control.gen_p >= control.gen_min))
        self.assertTrue(np.all(control.gen_p <= control.gen_max))

        splits = 0
        for pair in contingency_space(control):
            raw = dc_power_flow(control, pair)
            lpf = dc_power_flow(effective, pair)
            self.assertAlmostEqual(raw.island_penalty, lpf.island_penalty, msg=str(pair))
            if lpf.island_penalty:
                splits += 1
                self.assertFalse(lpf.feasible)
                self.assertGreaterEqual(lpf.island_penalty, 10.0)
        self.assertEqual(splits, 473)

    def test_checked_dispatch_respects_source_limits(self):
        source = self.network.generators
        with patch("pypsa.Network", side_effect=lambda path: self.network.copy()):
            case = make_n2_case("case39-control", 1000)
        np.testing.assert_array_equal(case.gen_max, source.p_nom * source.p_max_pu)
        np.testing.assert_array_equal(case.gen_min, source.p_nom * source.p_min_pu)
        self.assertTrue((source.p_set > case.gen_max).any())
        raw = _pypsa_case_to_gridcase(self.network.copy(), "case39", checked=True)
        self.assertAlmostEqual(raw.gen_p.sum(), raw.load.sum())
        self.assertTrue(np.all(raw.gen_p <= raw.gen_max))

    def test_island_flows_do_not_depend_on_bus_order(self):
        case = _pypsa_case_to_gridcase(self.network.copy(), "case39", checked=True)
        reverse = case.with_generation(case.gen_p)
        reverse.load = case.load[::-1].copy()
        reverse.slack = case.n_bus - 1 - case.slack
        reverse.gen_buses = case.n_bus - 1 - case.gen_buses
        reverse.from_bus = case.n_bus - 1 - case.from_bus
        reverse.to_bus = case.n_bus - 1 - case.to_bus
        reverse.bus_names = case.bus_names[::-1]
        for pair in contingency_space(case):
            expected = dc_power_flow(case, pair)
            if expected.island_penalty:
                actual = dc_power_flow(reverse, pair)
                self.assertAlmostEqual(expected.severity, actual.severity, msg=str(pair))
                np.testing.assert_allclose(expected.flows, actual.flows, atol=1e-7, rtol=0)

    def test_balanced_islands_still_have_separate_angle_references(self):
        case = _pypsa_case_to_gridcase(self.network.copy(), "case39")
        case.explicit_islands = True
        case = case.with_generation(np.zeros(case.n_gen))
        case.load.fill(0)
        outage = [case.branch_names.index(name) for name in ("line:L0", "transformer:T5")]
        result = dc_power_flow(case, outage, island_weight=3.0)
        self.assertFalse(result.feasible)
        self.assertEqual(result.island_penalty, 3.0)
        np.testing.assert_array_equal(result.flows, 0.0)

    def test_balance_uses_remaining_room_in_both_directions(self):
        case = make_synthetic_case(seed=1, n_gen=3)
        case.gen_min = np.array([10., 0., 0.])
        case.gen_max = np.array([20., 20., 10.])
        start = np.array([20., 10., 0.])
        np.testing.assert_allclose(_balance_dispatch(case, start, 40.), [20., 15., 5.])
        np.testing.assert_allclose(_balance_dispatch(case, start, 20.), [15., 5., 0.])
        for demand in (9., 51.):
            with self.assertRaisesRegex(ValueError, "aggregate generator bounds"):
                _balance_dispatch(case, start, demand)

    def test_default_keeps_raw_reactances(self):
        network = self.network.copy()
        case = _pypsa_case_to_gridcase(network, "case39")
        np.testing.assert_array_equal(case.x, np.r_[network.lines.x, network.transformers.x])

    def test_unsupported_branches(self):
        network = self.network.copy()
        with self.assertRaisesRegex(ValueError, "Unknown branch model"):
            _pypsa_case_to_gridcase(network, "case39", branch_model="typo")
        network.transformers.at["T1", "phase_shift"] = 2.0
        with self.assertRaisesRegex(ValueError, "T1.*phase shift"):
            _pypsa_case_to_gridcase(network, "case39", branch_model="pypsa_lpf")
        network.lines.at["L0", "x"] = 0.0
        with self.assertRaisesRegex(ValueError, "L0.*x_pu_eff"):
            _pypsa_case_to_gridcase(network, "case39", branch_model="pypsa_lpf")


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
