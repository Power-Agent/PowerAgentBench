"""AC reference for a *single monitored branch* on public synthetic networks.

Inputs use MATPOWER v2 matrix columns and external bus numbers. Outage and
monitor indices are zero-based input branch rows. The profile holds generator
voltage and uses Newton AC power flow without generator-Q-limit switching. A
branch violates its study rating when either terminal exceeds it in MVA.
"""
from __future__ import annotations

import math
from collections import defaultdict
from copy import deepcopy
from numbers import Integral

import numpy as np
from pypower.api import case14, case30, case57, case118, ppoption, runpf


CASE_LOADERS = {"case14": case14, "case30": case30, "case57": case57, "case118": case118}
OPTIONS = ppoption(PF_ALG=1, PF_TOL=1e-10, PF_MAX_IT=30, ENFORCE_Q_LIMS=0,
                   VERBOSE=0, OUT_ALL=0)
AUDIT_TOL_PU = 1e-7


def _table(case, key, width):
    data = np.asarray(case[key], dtype=float)
    if data.ndim != 2 or len(data) == 0 or data.shape[1] < width:
        raise ValueError(f"{key} must contain rows of at least {width} columns")
    if not np.isfinite(data).all():
        raise ValueError(f"nonfinite {key} input")
    return data[:, :width].copy()


def _index(value, count):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < count:
        raise ValueError("expected a zero-based branch index")
    return int(value)


def _case_and_monitor(case, apply_outages):
    mva = float(case["baseMVA"])
    limit = float(case["limit_mva"])
    if not all(math.isfinite(x) and x > 0 for x in (mva, limit)):
        raise ValueError("baseMVA and limit_mva must be finite and positive")
    bus = _table(case, "bus", 13)
    line = _table(case, "branch", 13)
    gen = _table(case, "gen", 10)
    # PYPOWER accepts ten generator input columns. The public fixtures use
    # all 21 standard columns, including machine capability fields.
    buses = set(bus[:, 0])
    if len(buses) != len(bus) or any(b < 0 or b != int(b) for b in buses):
        raise ValueError("invalid or repeated external bus ID")
    if not set(line[:, :2].flat) <= buses or not set(gen[:, 0]) <= buses:
        raise ValueError("unknown endpoint or generator bus")
    if set(bus[:, 1]) - {1, 2, 3} or np.count_nonzero(bus[:, 1] == 3) != 1:
        raise ValueError("expected one reference bus and one connected AC island")
    controlled = set(bus[bus[:, 1] != 1, 0])
    if controlled != set(gen[gen[:, 7] > 0, 0]):
        raise ValueError("profile expects each generator bus to be voltage controlled")
    n = len(line)
    monitor = _index(case["monitor_row"], n)
    outages = [_index(i, n) for i in case["outage_rows"]]
    if len(outages) != 2 or len(set(outages)) != 2 or monitor in outages:
        raise ValueError("expected two distinct outages and a distinct monitored branch")
    if np.any(line[[monitor, *outages], 10] <= 0):
        raise ValueError("outage and monitored branches must be initially in service")
    if abs(line[monitor, 5] - limit) > 1e-10:
        raise ValueError("declared limit disagrees with the monitored row's RATE_A")
    if apply_outages:
        line[outages, 10] = 0
    adjacency = defaultdict(list)
    for f, t, *rest in line[line[:, 10] > 0]:
        adjacency[f].append(t)
        adjacency[t].append(f)
    reached = set()
    frontier = [bus[0, 0]]
    while frontier:
        b = frontier.pop()
        if b not in reached:
            reached.add(b)
            frontier.extend(adjacency[b])
    if reached != buses:
        raise ValueError("outage disconnects the network")
    return {"version": "2", "baseMVA": mva, "bus": bus, "gen": gen, "branch": line}, monitor


def _native(ppc):
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        state, success = runpf(ppc, OPTIONS)
    if not success or not all(np.isfinite(state[key]).all() for key in ("bus", "branch", "gen")):
        raise ValueError("AC Newton reference did not return a finite converged state")
    return state


def _source_audit(ppc, state):
    # Independently reconstruct source pi-model currents, both oriented ends,
    # bus shunts and the solved injection at every bus. No solver admittance
    # matrix, network reduction or reported terminal is used in reconstruction.
    mva = ppc["baseMVA"]
    bv = state["bus"]
    voltage = dict(zip(bv[:, 0], bv[:, 7] * np.exp(1j * np.deg2rad(bv[:, 8])), strict=True))
    balance = {r[0]: -complex(r[2], r[3]) - complex(r[4], -r[5]) * abs(voltage[r[0]])**2
               for r in ppc["bus"]}
    for g in state["gen"]:
        if g[7] > 0:
            balance[g[0]] += complex(g[1], g[2])
    terminal_error = 0.0
    for row, reported in zip(ppc["branch"], state["branch"], strict=True):
        s_f = s_t = 0j
        if row[10] > 0:
            f, t, r, x, b = row[:5]
            if r == x == 0:
                raise ValueError("zero branch impedance")
            tap = (row[8] or 1.0) * np.exp(1j * np.deg2rad(row[9]))
            internal_v = voltage[f] / tap
            series_i = (internal_v - voltage[t]) / complex(r, x)
            y_charge = 0.5j * b
            i_f = (series_i + y_charge * internal_v) / tap.conjugate()
            i_t = -series_i + y_charge * voltage[t]
            s_f = voltage[f] * i_f.conjugate() * mva
            s_t = voltage[t] * i_t.conjugate() * mva
            balance[f] -= s_f
            balance[t] -= s_t
        err_f = abs(s_f - complex(reported[13], reported[14]))
        err_t = abs(s_t - complex(reported[15], reported[16]))
        terminal_error = max(terminal_error, err_f, err_t)
    balance_pu = max(map(abs, balance.values())) / mva
    if max(balance_pu, terminal_error / mva) > AUDIT_TOL_PU:
        raise ValueError("source AC nodal/terminal reconstruction failed")
    return float(balance_pu), float(terminal_error)


def _violations(state, monitor):
    bus, gen, br = (state[k] for k in ("bus", "gen", "branch"))
    gen = gen[gen[:, 7] > 0]
    active = br[:, 10] > 0
    magnitude = np.maximum(np.hypot(br[:, 13], br[:, 14]), np.hypot(br[:, 15], br[:, 16]))
    angles = dict(zip(bus[:, 0], bus[:, 8], strict=True))
    va = np.array([angles[f] - angles[t] for f, t in br[:, :2]])
    rated = active & (br[:, 5] > 0)
    other_rated = rated.copy()
    other_rated[monitor] = False
    rating_excess = np.maximum(0, magnitude-br[:, 5])
    return {
        "voltage_pu": float(max(0, (bus[:, 7]-bus[:, 11]).max(), (bus[:, 12]-bus[:, 7]).max())),
        "generation_mw": float(max(0, (gen[:, 1]-gen[:, 8]).max(), (gen[:, 9]-gen[:, 1]).max())),
        "generation_mvar": float(max(0, (gen[:, 2]-gen[:, 3]).max(), (gen[:, 4]-gen[:, 2]).max())),
        "rating_mva": float(rating_excess[rated].max(initial=0)),
        "other_rating_mva": float(rating_excess[other_rated].max(initial=0)),
        "angle_deg": float(max(0, (br[:, 11]-va)[active & (br[:, 11] != 0)].max(initial=0),
                               (va-br[:, 12])[active & (br[:, 12] != 0)].max(initial=0))),
    }


def _measure(case, apply_outages):
    ppc, monitor = _case_and_monitor(case, apply_outages)
    state = _native(ppc)
    balance, terminal = _source_audit(ppc, state)
    pf, qf, pt, qt = map(float, state["branch"][monitor, 13:17])
    flow = max(math.hypot(pf, qf), math.hypot(pt, qt))
    rating = float(case["limit_mva"])
    return {"overload": flow > rating, "max_terminal_mva": flow, "margin_mva": rating-flow,
            "p_from_mw": pf, "q_from_mvar": qf, "p_to_mw": pt, "q_to_mvar": qt,
            "max_nodal_residual_pu": balance, "max_terminal_reconstruction_mva": terminal,
            "limit_excess": _violations(state, monitor)}


def solve(case):
    """Return the verified post-outage alarm for the named line only."""
    return _measure(case, True)


def intact(case):
    """Measure before the scheduled outage, including all input operating limits."""
    return _measure(case, False)


def build_suite():
    """Rebuild 16 public stress-test groups from version-pinned PYPOWER network inputs."""
    groups = []
    for network, loader in CASE_LOADERS.items():
        raw = loader()
        spec = FAMILIES[network]
        gen = np.zeros((len(raw["gen"]), 21))
        cols = min(21, raw["gen"].shape[1])
        gen[:, :cols] = raw["gen"][:, :cols]
        gen[:, 1], gen[:, 2], gen[:, 5] = spec["pg"], 0, spec["vg"]
        bus = raw["bus"][:, :13].copy()
        bus[:, 7], bus[:, 8] = 1, 0
        for o1, o2, monitor, rating, donor, receiver, delta, reverse in spec["pairs"]:
            branch = raw["branch"][:, :13].copy()
            branch[monitor, 5] = rating
            case = {"baseMVA": float(raw["baseMVA"]), "bus": bus.tolist(), "gen": gen.tolist(),
                    "branch": branch.tolist(), "monitor_row": monitor, "outage_rows": [o1, o2],
                    "limit_mva": rating}
            other = deepcopy(case)
            other["gen"][donor][1] -= delta
            other["gen"][receiver][1] += delta
            if reverse:
                case, other = other, case
            permuted = deepcopy(other)
            permuted["gen"].reverse()
            groups.append({"network": network, "base": case, "changed": other, "permuted": permuted})
    return groups


# Frozen operating points and study ratings. Rows use the original PYPOWER
# ordering. A pair tuple is (two outages, monitor, MVA rating, PG donor,
# PG recipient, transferred MW, reverse order). The generators' P/V starting
# schedules were obtained from a feasible AC dispatch prior to screening.
FAMILIES = {'case14': {'pg': [191.49592, 36.28492, 24.65185, 8.00006, 8.00041],
            'vg': [1.0455999, 1.0256367, 0.999559, 1.0455992, 1.0455993],
            'pairs': [[14, 18, 9, 42, 2, 3, 13, False], [3, 8, 2, 65, 1, 2, 19, True],
                      [3, 12, 2, 65, 1, 2, 19, False], [8, 10, 7, 40, 2, 4, 13, False]]},
 'case30': {'pg': [41.52098, 55.38061, 22.74361, 39.94779, 16.27762, 16.20292],
            'vg': [0.9800961, 0.9764368, 1.0140401, 1.0669901, 1.0237127, 1.0628519],
            'pairs': [[29, 34, 31, 11, 2, 4, 7, True], [13, 30, 29, 20.0, 2, 4, 10, False],
                      [10, 30, 29, 17.5, 2, 4, 7, True], [28, 30, 29, 25, 2, 4, 7, True]]},
 'case57': {'pg': [142.63684, 87.79194, 45.07819, 72.86108, 459.71818, 97.67961, 361.61863],
            'vg': [1.0072982, 1.0053264, 1.0012247, 1.0236995, 1.041928, 1.0019847, 0.9898037],
            'pairs': [[6, 12, 21, 87.5, 4, 2, 52, False], [11, 25, 23, 30, 4, 2, 52, True],
                      [11, 33, 23, 30, 4, 2, 52, False], [11, 74, 23, 40, 4, 2, 52, False]]},
 'case118': {'pg': [26.60563, 1e-05, 0.00505, 1e-05, 401.70399, 85.80162, 20.99334, 13.29964,
                    21.68197, 1e-05, 193.69972, 279.61478, 9.96381, 7.24956, 14.92862, 4.95721,
                    10.74567, 49.47122, 41.10889, 19.04053, 193.28139, 49.55205, 32.31394, 32.75349,
                    149.69283, 148.36987, 0.0, 352.08741, 348.68344, 453.4313, 2e-05, 2e-05, 3e-05,
                    17.06274, 23.02872, 1e-05, 430.6925, 0.0, 3.62584, 501.55859, 0.0, 0.0, 0.0, 0.0,
                    231.23955, 38.24183, 6e-05, 5.22326, 29.11435, 7.05124, 35.23802, 36.56101, 3e-05,
                    0.0],
             'vg': [1.0305449, 1.0575999, 1.0503006, 1.0386447, 1.0506925, 1.0475651, 1.0462322,
                    1.0480313, 1.0453638, 1.0437512, 1.0576, 1.0236003, 1.0389429, 1.0361604,
                    1.038624, 1.0535598, 1.0519696, 1.0400291, 1.0379737, 1.0347006, 1.0464605,
                    1.02799, 1.0279073, 1.0276099, 1.0433987, 1.0445723, 1.0403049, 1.0129481, 1.0576,
                    1.0576, 1.0368641, 1.0373594, 1.035854, 1.0191649, 1.0087404, 1.0443072, 1.0576,
                    1.0477297, 1.0547503, 1.0576, 1.0393508, 1.0432204, 1.0475106, 1.0516529,
                    1.056075, 1.0490278, 1.0401273, 1.0379619, 1.0317871, 1.0390639, 1.0467809,
                    1.0317204, 1.0530558, 1.0111977],
             'pairs': [[17, 97, 98, 157.5, 20, 36, 80, True], [63, 103, 64, 30, 20, 36, 80, True],
                       [98, 178, 97, 170, 20, 27, 76, True], [97, 104, 98, 220, 20, 36, 80, True]]}}
