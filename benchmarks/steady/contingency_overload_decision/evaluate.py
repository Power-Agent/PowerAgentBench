"""Public panels, evaluator-owned pair keys, and decision scoring."""
import copy
import hashlib
import hmac
import json
import math
import secrets
from pathlib import Path

ROLES = ("base", "changed", "permuted")
LABELS = {"clear", "overload", "abstain"}
FIELDS = ("baseMVA", "bus", "branch", "gen", "outage_rows", "monitor_row", "limit_mva")
TASK = "steady_contingency_overload_decision"
TERMINALS = ("p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar")
LIMITS = ("voltage_pu", "generation_mw", "generation_mvar", "rating_mva", "other_rating_mva", "angle_deg")


def distinct_members(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=distinct_members,
                      parse_constant=reject_constant)


def reject_constant(value):
    raise ValueError(f"Nonfinite JSON number: {value}")


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def public_case(case):
    result = {k: copy.deepcopy(case[k]) for k in FIELDS}
    for table, width in (("bus", 13), ("branch", 13), ("gen", 21)):
        result[table] = [row[:width] for row in result[table]]
    if not math.isfinite(result["limit_mva"]) or result["limit_mva"] <= 0:
        raise ValueError("The monitored branch must have a positive finite MVA limit")
    if not math.isfinite(result["baseMVA"]) or result["baseMVA"] <= 0:
        raise ValueError("Invalid system base")
    branches = len(result["branch"])
    outages = result["outage_rows"]
    indices = [*outages, result["monitor_row"]]
    if len(outages) != 2 or len(set(indices)) != 3:
        raise ValueError("Two different outages and a surviving monitor are required")
    if any(type(i) is not int or not 0 <= i < branches for i in indices):
        raise ValueError("Invalid source branch row")
    if result["branch"][result["monitor_row"]][5] != result["limit_mva"]:
        raise ValueError("The decision limit must match the monitored branch RATE_A")
    return result


def external_case(case):
    """Keep unsolved source quantities. A single balancing machine has no scheduled PG."""
    result = public_case(case)
    for table, minimum in (("bus", 13), ("branch", 13), ("gen", 10)):
        for row in result[table]:
            if len(row) < minimum or any(type(v) not in (int, float) or not math.isfinite(v) for v in row):
                raise ValueError(f"Invalid numeric {table} source row")
    if any(r[7] != 1 or r[8] != 0 for r in result["bus"]) or any(r[2] != 0 for r in result["gen"]):
        raise ValueError("Supply flat bus VM=1, VA=0 and zero generator QG for all rows")
    refs = [r[0] for r in result["bus"] if r[1] == 3]
    balancing = [g for g in result["gen"] if g[0] in refs and g[7] > 0]
    if len(refs) != 1 or len(balancing) != 1:
        raise ValueError("The external profile requires a single online reference-bus generator")
    balancing[0][1] = 0.0
    for gen in result["gen"]:
        if gen[7] > 0 and gen[0] != refs[0] and not gen[9] <= gen[1] <= gen[8]:
            raise ValueError("Online non-slack PG outside its scheduled MW limits")
    return result


def validate_redispatch(base, changed):
    if any(base[k] != changed[k] for k in FIELDS if k != "gen"):
        raise ValueError("Redispatch must preserve bus data, topology, outage and monitored rating")
    if len(base["gen"]) != len(changed["gen"]):
        raise ValueError("Redispatch changed generator population")
    slack = {r[0] for r in base["bus"] if r[1] == 3}
    gains = []
    for a, b in zip(base["gen"], changed["gen"], strict=True):
        if a[:1] + a[2:] != b[:1] + b[2:]:
            raise ValueError("Only scheduled generator MW can change in a redispatch")
        delta = b[1] - a[1]
        if delta:
            if a[7] <= 0 or a[0] in slack or any(not a[9] <= pg <= a[8] for pg in (a[1], b[1])):
                raise ValueError("Altered generator must be in service, within its MW limits and away from slack")
            gains.append((a[0], delta))
    if (len(gains) != 2 or gains[0][0] == gains[1][0] or
            not math.isclose(math.fsum(v for _, v in gains), 0, abs_tol=1e-7)):
        raise ValueError("Transfer MW between two distinct non-slack buses with unchanged scheduled total")


def observation(case, result):
    if not isinstance(result, dict) or type(result.get("max_terminal_mva")) not in (int, float):
        raise ValueError("Oracle omitted a numeric max_terminal_mva")
    mva = result["max_terminal_mva"]
    if not math.isfinite(mva) or mva < 0:
        raise ValueError("Oracle returned invalid apparent power")
    overloaded = mva > case["limit_mva"]
    if result.get("overload") is not overloaded:
        raise ValueError("Oracle decision and terminal MVA disagree")
    return {"status": "ok", "max_terminal_mva": float(mva), "overload": overloaded}


def observe(case, solver):
    try:
        result = solver(copy.deepcopy(case))
    except (ArithmeticError, ValueError, RuntimeError) as error:
        return {"status": "unavailable", "reason": type(error).__name__}
    return observation(case, result)


def qualified_measurement(case, solver, intact):
    result = solver(copy.deepcopy(case))
    obs = observation(case, result)
    fields = (*TERMINALS, "max_nodal_residual_pu", "max_terminal_reconstruction_mva")
    if any(type(result.get(k)) not in (float, int) or not math.isfinite(result[k]) for k in fields):
        raise ValueError("Missing or invalid oriented terminals or AC reconstruction residuals")
    flows = tuple(result[k] for k in TERMINALS)
    loading = max(math.hypot(*flows[:2]), math.hypot(*flows[2:]))
    if not math.isclose(loading, obs["max_terminal_mva"], abs_tol=1e-7, rel_tol=1e-9):
        raise ValueError("Oriented terminal measurements disagree with loading")
    margin = case["limit_mva"] - obs["max_terminal_mva"]
    if (margin if intact else abs(margin)) <= 1:
        raise ValueError("Monitored line lacks the required >1 MVA decision margin")
    excess = result.get("limit_excess")
    if not isinstance(excess, dict) or any(type(excess.get(k)) not in (int, float) or
            not math.isfinite(excess[k]) or excess[k] < 0 for k in LIMITS):
        raise ValueError("Missing or invalid operating-limit excess")
    for k in LIMITS:
        if (intact or k != "rating_mva") and excess[k] >= 1e-5:
            raise ValueError(f"Operating limit exceeded: {k}={excess[k]}")
    residuals = (result["max_nodal_residual_pu"], result["max_terminal_reconstruction_mva"] / case["baseMVA"])
    if min(residuals) < 0 or max(residuals) > 1e-7:
        raise ValueError("AC reconstruction residual outside tolerance")
    return obs, flows


def qualify_group(cases, solver, phase, context):
    observations, terminals = {}, {}
    for role, case in cases.items():
        try:
            observations[role], terminals[role] = qualified_measurement(case, solver, phase == "intact")
        except (ArithmeticError, KeyError, IndexError, TypeError, ValueError, RuntimeError) as error:
            raise ValueError(f"{context} {role} {phase} qualification: {error}") from error
    for field, a, b in zip(TERMINALS, terminals["changed"], terminals["permuted"], strict=True):
        if not math.isclose(a, b, abs_tol=1e-6, rel_tol=1e-9):
            raise ValueError(f"{context} {phase} permutation control differs on {field}")
    return observations


def make_panel(groups, holdout, split, solver, budget=None, seed=None, *, intact_solver=None):
    """Prepare new opaque IDs on every private run. Seed is for public replays."""
    networks = {g["network"] for g in groups}
    holdout = set(holdout)
    if not holdout or not holdout < networks:
        raise ValueError("Provide disjoint nonempty development and holdout network sets")
    if split not in ("development", "holdout"):
        raise ValueError("Invalid network split")
    selected = holdout if split == "holdout" else networks - holdout
    secret = secrets.token_bytes(32) if seed is None else str(seed).encode()
    public_rows, truth, pairs = [], {}, []
    source_owners = {}
    for index, group in enumerate(groups):
        context = f"Group {index} ({group['network']})"
        cases = {}
        for role in ROLES:
            try:
                cases[role] = (public_case if intact_solver is None else external_case)(group[role])
            except (ArithmeticError, KeyError, IndexError, TypeError, ValueError) as error:
                raise ValueError(f"{context} {role} source input: {error}") from error
        base, changed, permuted = (cases[role] for role in ROLES)
        # Unit permutation is an exact control. Compare rows as multisets (including duplicates).
        static = [k for k in FIELDS if k != "gen"]
        if any(changed[k] != permuted[k] for k in static) or (
                sorted(changed["gen"]) != sorted(permuted["gen"])):
            raise ValueError("Invalid generator-order control")
        if changed["gen"] == permuted["gen"]:
            raise ValueError("Permutation did not change the source representation")
        validate_redispatch(base, changed)
        network = group["network"]
        # Detect repeated public topology even with a different OP, circuit order or direction.
        topology = [sorted(b[0] for b in base["bus"]),
                    sorted(sorted(r[:2]) for r in base["branch"])]
        owner = source_owners.setdefault(digest(topology), network)
        if owner != network:
            raise ValueError("The same source topology occurs under multiple network names")
        if network not in selected:
            continue
        qualified = None
        if intact_solver is not None:
            qualify_group(cases, intact_solver, "intact", context)
            qualified = qualify_group(cases, solver, "post-outage", context)
        pair = {"network": network}
        for role, case in cases.items():
            identifier = hmac.new(secret, f"{index}/{role}".encode(), hashlib.sha256).hexdigest()[:24]
            public_rows.append({"id": identifier, "input": case})
            truth[identifier] = qualified[role] if qualified is not None else observe(case, solver)
            pair[role] = identifier
        ca, pe = truth[pair["changed"]], truth[pair["permuted"]]
        if (ca["status"] == pe["status"] == "ok" and (ca["overload"] != pe["overload"] or
                not math.isclose(ca["max_terminal_mva"], pe["max_terminal_mva"], abs_tol=1e-6, rel_tol=1e-9))):
            raise ValueError("Oracle failed the physical permutation control")
        pairs.append(pair)
    public_rows.sort(key=lambda r: r["id"])
    if budget is None:
        budget = len(pairs)
    if type(budget) is not int or not 0 <= budget <= len(public_rows):
        raise ValueError("Budget outside panel size")
    panel = {"task": TASK, "budget": budget, "cases": public_rows}
    panel["panel_id"] = digest(panel)
    key = {"task": TASK, "panel_id": panel["panel_id"], "budget": budget, "split": split,
           "networks": sorted(selected), "source_hashes": {
               r["id"]: digest(r["input"]) for r in public_rows}, "pairs": pairs, "truth": truth}
    return panel, key


def check_panel(panel):
    payload = {k: v for k, v in panel.items() if k != "panel_id"}
    if panel.get("task") != TASK or digest(payload) != panel.get("panel_id"):
        raise ValueError("Public panel identity mismatch")
    ids = [row["id"] for row in panel["cases"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate case ID")
    if type(panel["budget"]) is not int or not 0 <= panel["budget"] <= len(ids):
        raise ValueError("Invalid AC query budget")


def inspect_cases(panel, requests, solver):
    check_panel(panel)
    if not isinstance(requests, list) or any(not isinstance(x, str) for x in requests):
        raise ValueError("Queries must be a list of case IDs")
    if len(requests) > panel["budget"] or len(requests) != len(set(requests)):
        raise ValueError("Exceeded exact-validation budget or repeated ID")
    inputs = {row["id"]: row["input"] for row in panel["cases"]}
    if not set(requests) <= inputs.keys():
        raise ValueError("Unknown query ID")
    return {identifier: observe(inputs[identifier], solver) for identifier in requests}


def validate_decisions(decisions, ids):
    if not isinstance(decisions, dict) or not decisions.keys() <= ids:
        raise ValueError("Decisions contain an unexpected ID or structure")
    if any(not isinstance(v, str) or v not in LABELS for v in decisions.values()):
        raise ValueError("Use clear, overload or abstain for each submitted decision")


def require_submission(key, submission):
    if key["task"] != TASK or key["panel_id"] != submission.get("panel_id"):
        raise ValueError("Submission and held-out key describe different panels")
    actual = set(key["truth"])
    if set(key["source_hashes"]) != actual:
        raise ValueError("Incomplete source hashes in evaluator key")
    ids = [g[role] for g in key["pairs"] for role in ROLES]
    if len(ids) != len(set(ids)) or set(ids) != actual:
        raise ValueError("Invalid evaluator pair coordinates")
    decisions = submission.get("decisions")
    validate_decisions(decisions, actual)
    observations = submission.get("observations", {})
    if not isinstance(observations, dict) or not observations.keys() <= actual or len(observations) > key["budget"]:
        raise ValueError("Invalid transcript or over-budget submission")
    for i, observation in observations.items():
        expected = key["truth"][i]
        if not isinstance(observation, dict) or observation.get("status") != expected["status"]:
            raise ValueError("Observation status differs from evaluator")
        if expected["status"] == "ok":
            mva = observation.get("max_terminal_mva")
            if (type(mva) not in (int, float) or not math.isfinite(mva) or
                    not math.isclose(mva, expected["max_terminal_mva"], rel_tol=1e-8, abs_tol=1e-7)
                    or observation.get("overload") is not expected["overload"]):
                raise ValueError("Observation disagrees with the evaluator")


def label(truth):
    if truth["status"] != "ok":
        return "unavailable"
    return "overload" if truth["overload"] else "clear"


def ratio(n, d):
    return n / d if d else None


def metrics(pairs, truth, decisions):
    counts = dict.fromkeys(("cases", "oracle_unavailable", "unavailable_clear", "unavailable_overload",
                            "unavailable_abstain", "unavailable_missing", "assessed_cases", "correct", "abstentions",
                            "missing", "missed_overloads", "false_alarms", "overloads", "clear_cases",
                            "flip_pairs", "correct_flip_pairs", "stable_pairs", "correct_stable_pairs",
                            "order_pairs", "order_consistent_pairs", "correct_order_pairs",
                            "unassessed_dispatch_pairs", "unassessed_order_pairs"), 0)
    for pair in pairs:
        expected, choices = {}, {}
        for role in ROLES:
            i = pair[role]
            counts["cases"] += 1
            expected[role] = e = label(truth[i])
            choices[role] = p = decisions.get(i, "missing")
            if e == "unavailable":
                counts["oracle_unavailable"] += 1
                counts["unavailable_" + p] += 1
                continue
            counts["assessed_cases"] += 1
            counts["overloads" if e == "overload" else "clear_cases"] += 1
            if e == p:
                counts["correct"] += 1
            elif p == "missing":
                counts["missing"] += 1
            elif p == "abstain":
                counts["abstentions"] += 1
            elif p == "clear":
                counts["missed_overloads"] += 1
            else:
                counts["false_alarms"] += 1
        if "unavailable" in (expected["base"], expected["changed"]):
            counts["unassessed_dispatch_pairs"] += 1
        else:
            name = "stable_pairs" if expected["base"] == expected["changed"] else "flip_pairs"
            counts[name] += 1
            counts["correct_" + name] += int(all(choices[r] == expected[r] for r in ("base", "changed")))
        if "unavailable" in (expected["changed"], expected["permuted"]):
            counts["unassessed_order_pairs"] += 1
        else:
            counts["order_pairs"] += 1
            same = choices["changed"] == choices["permuted"] and choices["changed"] in {"clear", "overload"}
            counts["order_consistent_pairs"] += int(same)
            counts["correct_order_pairs"] += int(same and choices["changed"] == expected["changed"])
    n = counts["assessed_cases"]
    return {**counts, "correct_flip_rate": ratio(counts["correct_flip_pairs"], counts["flip_pairs"]),
            "correct_stable_rate": ratio(counts["correct_stable_pairs"], counts["stable_pairs"]),
            "correct_order_rate": ratio(counts["correct_order_pairs"], counts["order_pairs"]),
            "coverage": ratio(n-counts["missing"]-counts["abstentions"], n),
            "accuracy_over_all_assessed": ratio(counts["correct"], n)}


def score(key, submission):
    require_submission(key, submission)
    decisions = submission["decisions"]
    pairs = key["pairs"]
    return {"task": TASK, "panel_id": key["panel_id"], "split": key["split"],
            "metrics": metrics(pairs, key["truth"], decisions),
            "by_network": {name: metrics([g for g in pairs if g["network"] == name], key["truth"], decisions)
                           for name in sorted({g["network"] for g in pairs})},
            "recorded_queries": len(submission.get("observations", {})), "budget": key["budget"],
            "budget_evidence": ("transcript_values_checked_against_oracle" if "observations" in submission
                                else "external_submission_no_transcript"),
            "unaudited_external_compute": True}


def compare(panel, key, before, after):
    check_panel(panel)
    if panel["panel_id"] != key["panel_id"]:
        raise ValueError("Replay inputs and evaluator key differ")
    summaries = [score(key, result) for result in (before, after)]
    changes = []
    for row in panel["cases"]:
        i = row["id"]
        if digest(row["input"]) != key["source_hashes"][i]:
            raise ValueError("Replay source identity changed")
        old, new = (s["decisions"].get(i, "missing") for s in (before, after))
        if old == new:
            continue
        expected = label(key["truth"][i])
        kind = "changed_unresolved"
        if expected != "unavailable":
            if old == expected:
                kind = "regression"
            elif new == expected:
                kind = "improvement"
        changes.append({"case_id": i, "input_sha256": key["source_hashes"][i],
                        "before": old, "after": new, "oracle": key["truth"][i],
                        "classification": kind, "input": row["input"]})
    return {"panel_id": panel["panel_id"], "before": summaries[0], "after": summaries[1],
            "changes": changes}
