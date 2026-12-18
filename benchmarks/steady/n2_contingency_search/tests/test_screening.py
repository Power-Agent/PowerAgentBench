"""Screening must not spend outage validations or reuse an earlier dispatch."""

import pytest

from n2_contingency_search import steady_state_agentic as grid


@pytest.mark.parametrize("agent", [
    grid.HybridToolAgent, grid.LODFAgent, grid.BaseLoadingAgent, grid.DegreeAgent,
])
def test_one_intact_solve_per_search(monkeypatch, agent):
    case = grid.make_synthetic_case(3)
    pairs = grid.contingency_space(case)[:32]
    solve = grid.dc_power_flow
    calls = []

    def count(case, outage=(), **kwargs):
        calls.append(tuple(outage))
        return solve(case, outage, **kwargs)

    monkeypatch.setattr(grid, "dc_power_flow", count)
    search = agent(8, 4)
    for seed in [1000, 1001]:
        calls.clear()
        current = grid.perturb_operating_point(case, seed)
        result = search.run(current, pairs)
        assert calls == [(), *result.validated]
        assert len(result.validated) == 8
        assert result.validation_budget == 8
        assert result.validated == {c: solve(current, c).severity for c in result.validated}


@pytest.mark.parametrize("tool", ["rank_base_loading", "rank_lodf"])
def test_tool_scores_match_individual_solves(tool):
    case = grid.make_synthetic_case(5)
    pairs = grid.contingency_space(case)[:30]
    server = grid.SteadyN2ToolServer(case, pairs, validation_budget=12, report_k=4)
    lodf = grid.lodf_matrix(case)
    scores = [
        (c, grid.predicted_nk_severity(case, c, lodf) if tool == "rank_lodf"
         else grid.base_loading_score(case, c))
        for c in pairs
    ]
    scores.sort(key=lambda pair: pair[1], reverse=True)
    response, _, _ = server.execute(tool, {"top_n": 10})
    assert response["remaining_validations"] == 12
    assert response["ranked"] == [
        {"outage": list(c), "score": round(v, 6)} for c, v in scores[:10]
    ]
