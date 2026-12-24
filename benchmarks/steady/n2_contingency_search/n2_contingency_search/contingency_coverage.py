"""Measure N-2 search coverage for connected and islanding outages."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from n2_contingency_search.steady_state_agentic import (
    AgentOutput,
    Contingency,
    GridCase,
    _connected_components,
    evaluate_contingencies,
)


def _components(case: GridCase, outage: Contingency) -> list[list[int]]:
    edges = [
        (a, b)
        for i, (a, b) in enumerate(zip(case.from_bus, case.to_bus))
        if i not in outage
    ]
    return _connected_components(case.n_bus, edges)


def screen_by_imbalance(
    case: GridCase, candidates: Iterable[Contingency], budget: int, report_k: int
) -> AgentOutput:
    """Rank by separated net injections before spending the validation budget."""
    injections = case.base_injection

    def imbalance(outage: Contingency) -> float:
        groups = _components(case, outage)
        return sum(abs(float(injections[sorted(group)].sum())) for group in groups)

    if budget < 0 or report_k <= 0:
        raise ValueError("budget must be nonnegative and report_k must be positive")
    ranked = sorted(candidates, key=imbalance, reverse=True)
    values = evaluate_contingencies(case, ranked[:budget])
    reported = sorted(values, key=values.__getitem__, reverse=True)[:report_k]
    return AgentOutput(
        "Component imbalance", values, reported, validation_budget=budget
    )


def _cutoff_group(ranked, targets, oracle):
    """All eligible candidates tied with the last selected target."""
    if not targets:
        return set()
    cutoff = oracle[ranked[len(targets) - 1]]
    return {candidate for candidate in ranked if oracle[candidate] == cutoff}


def _hit_bounds(targets, tied, observed):
    """Minimum and maximum hits over all choices at the tied cutoff."""
    fixed_hits = len((targets - tied) & observed)
    available_slots = len(targets & tied)
    observed_ties = len(tied & observed)
    minimum = max(0, available_slots - (len(tied) - observed_ties))
    maximum = min(available_slots, observed_ties)
    return fixed_hits + minimum, fixed_hits + maximum


class ConnectivityReport:
    """Group the hidden ranking once per case, then score completed runs."""

    def __init__(self, case: GridCase, oracle: Mapping[Contingency, float], top_m: int):
        if top_m <= 0:
            raise ValueError("top_m must be positive")
        ranked = sorted(oracle, key=oracle.__getitem__, reverse=True)
        self.top = set(ranked[:top_m])
        self.global_cutoff = _cutoff_group(ranked, self.top, oracle)
        # A balanced island can have zero net injection. Use topology alone.
        islands = {c for c in ranked if len(_components(case, c)) > 1}
        # A pair can split the network even though neither branch is a bridge.
        # Check branch IDs individually so parallel circuits stay distinct.
        bridges = {i for i in range(case.n_line) if len(_components(case, (i,))) > 1}
        with_bridge = {c for c in islands if not bridges.isdisjoint(c)}
        self.groups = {
            "connected": set(ranked) - islands,
            "islanding": islands,
            "with_bridge": with_bridge,
            "pair_only": islands - with_bridge,
        }
        self.targets = {}
        self.cutoffs = {}
        for name, members in self.groups.items():
            group_ranking = [candidate for candidate in ranked if candidate in members]
            targets = set(group_ranking[:top_m])
            self.targets[name] = targets
            self.cutoffs[name] = _cutoff_group(group_ranking, targets, oracle)

    def score(self, output: AgentOutput) -> dict[str, int | float | None]:
        validated = output.validated.keys()
        reported_validated = set(output.reported) & validated
        minimum, maximum = _hit_bounds(self.top, self.global_cutoff, reported_validated)
        row: dict[str, int | float | None] = {
            "global_top_count": len(self.top),
            "global_top_reported_validated": len(self.top & reported_validated),
            "global_top_cutoff_size": len(self.global_cutoff),
            "global_top_reported_validated_min": minimum,
            "global_top_reported_validated_max": maximum,
        }
        for name, members in self.groups.items():
            targets = self.targets[name]
            hits = len(targets & validated)
            row[f"{name}_candidates"] = len(members)
            row[f"{name}_in_global_top"] = len(members & self.top)
            row[f"{name}_validated"] = len(members & validated)
            row[f"{name}_top_count"] = len(targets)
            row[f"{name}_top_found"] = hits
            row[f"{name}_top_recall"] = hits / len(targets) if targets else None
            tied = self.cutoffs[name]
            minimum, maximum = _hit_bounds(targets, tied, validated)
            row[f"{name}_top_cutoff_size"] = len(tied)
            row[f"{name}_top_found_min"] = minimum
            row[f"{name}_top_found_max"] = maximum
        return row
