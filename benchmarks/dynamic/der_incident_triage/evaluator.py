"""Offline evaluator for the DER incident-triage benchmark.

Deterministic, stdlib-only implementation of the SEP-053 Level 2 detector rules
that `odse.detectors.PhysicalHeuristicDetector` implements. It exists so the
benchmark's tests and do-nothing baseline can run without the `odse` package,
network access or any licensed software (AGENTS.md section 6.7).

The physics formulas mirror `odse.physics`:
  - Faiman cell temperature:      T_cell = T_amb + G / (u0 + u1 * wind)
  - Expected AC power (kW):       p_exp = clip(p_rated * G/1000 *
                                               (1 + gamma*(T_cell - t_ref)) * eta, 0, p_rated)
  - delta_p_norm:                 (kW - p_exp) / p_rated
  - delta_t_divergence:           T_inv - T_cell   (when an inverter temp column exists)

Detectors (thresholds match PhysicalHeuristicDetector defaults):
  - binary_dropout:      G > g_min_dropout AND delta_p_norm < -tau_dropout   -> critical
  - thermal_divergence:  delta_t_divergence > tau_thermal sustained >= min_consecutive -> warning
  - rolling_cusum:       PR_CUSUM > h_threshold                               -> warning
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

# Defaults mirror odse.physics / PhysicalHeuristicDetector.
U0 = 25.0
U1 = 6.84
WIND_DEFAULT = 1.0
G_REF = 1000.0
T_REF = 25.0
ETA_HIGH_LOAD = 0.986
GAMMA_DEFAULT = -0.0035

TAU_DROPOUT = 0.50
G_MIN_DROPOUT = 200.0
TAU_THERMAL = 15.0
MIN_CONSECUTIVE = 3
K_SIGMA = 0.5
H_THRESHOLD = 4.0
G_MIN_CUSUM = 100.0


def _resolve(row: dict, candidates: tuple[str, ...]) -> float | None:
    for key in candidates:
        if key in row and row[key] not in (None, ""):
            try:
                return float(row[key])
            except (TypeError, ValueError):
                return None
    return None


def _faiman_cell_temp(g: float, t_amb: float, wind: float = WIND_DEFAULT) -> float:
    return t_amb + (max(g, 0.0) / (U0 + U1 * max(wind, 0.0)))


def _expected_ac_power(g: float, t_cell: float, p_rated_kw: float,
                       gamma: float = GAMMA_DEFAULT) -> float:
    irr_ratio = max(g, 0.0) / G_REF
    temp_derate = max(1.0 + gamma * (t_cell - T_REF), 0.5)
    p_dc = p_rated_kw * irr_ratio * temp_derate
    load_ratio = min(max(p_dc / p_rated_kw, 0.0), 1.0)
    eta = (ETA_HIGH_LOAD - 0.02 * (2.718281828 ** (-15.0 * load_ratio))) if load_ratio > 0.05 else 0.90
    p_ac = min(max(p_dc * eta, 0.0), p_rated_kw)
    if g < 5.0:
        return 0.0
    return p_ac


def load_telemetry(csv_path: str | Path) -> list[dict]:
    """Load a telemetry CSV into a list of row dicts with numeric coercion."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"telemetry file not found: {csv_path}")
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            row: dict = {"timestamp": raw.get("timestamp", "")}
            for src, dst in (
                ("kW", "kW"), ("active_power_kW", "kW"), ("p_mp", "kW"),
                ("power_kw", "kW"), ("power", "kW"),
                ("poa_irradiance", "poa_irradiance"), ("poa_global", "poa_irradiance"),
                ("irradiance", "poa_irradiance"), ("ghi", "poa_irradiance"),
                ("ambient_temperature_c", "ambient_temperature_c"), ("temp_air", "ambient_temperature_c"),
                ("temperature", "temperature"), ("temperature_c", "temperature"),
                ("wind_speed_ms", "wind_speed_ms"), ("wind_speed", "wind_speed_ms"),
            ):
                if src in raw and raw[src] not in (None, ""):
                    try:
                        row[dst] = float(raw[src])
                    except (TypeError, ValueError):
                        pass
            rows.append(row)
    return rows


def detect(rows: list[dict], rated_capacity_kw: float) -> list[dict]:
    """Run all three detectors; return a list of anomaly events (sorted by time)."""
    if not rated_capacity_kw or rated_capacity_kw <= 0:
        raise ValueError("rated_capacity_kw must be positive")

    # Pass 1: compute residuals per row.
    enriched: list[dict] = []
    for row in rows:
        g = row.get("poa_irradiance", 0.0) or 0.0
        amb = row.get("ambient_temperature_c", T_REF) or T_REF
        wind = row.get("wind_speed_ms", WIND_DEFAULT) or WIND_DEFAULT
        kw = row.get("kW", 0.0) or 0.0
        t_cell = _faiman_cell_temp(g, amb, wind)
        p_exp = _expected_ac_power(g, t_cell, rated_capacity_kw)
        delta_p_norm = (kw - p_exp) / rated_capacity_kw
        inv = row.get("temperature")
        delta_t = (inv - t_cell) if inv is not None else None
        enriched.append({
            "timestamp": row["timestamp"],
            "poa_irradiance": g,
            "p_expected": p_exp,
            "delta_p_norm": delta_p_norm,
            "delta_t_divergence": delta_t,
        })

    events: list[dict] = []

    # Detector 1: binary dropout.
    for rec in enriched:
        if rec["poa_irradiance"] > G_MIN_DROPOUT and rec["delta_p_norm"] < -TAU_DROPOUT:
            events.append({
                "timestamp": rec["timestamp"],
                "detector_type": "binary_dropout",
                "severity": "critical",
                "residual_value": round(rec["delta_p_norm"], 6),
                "rule_triggered": f"delta_p_norm<-{TAU_DROPOUT}&G>{G_MIN_DROPOUT}",
            })

    # Detector 2: thermal divergence (sustained >= MIN_CONSECUTIVE).
    if any(rec["delta_t_divergence"] is not None for rec in enriched):
        above = [rec["delta_t_divergence"] is not None and rec["delta_t_divergence"] > TAU_THERMAL
                 for rec in enriched]
        run_start = 0
        n = len(above)
        i = 0
        while i < n:
            if not above[i]:
                i += 1
                continue
            j = i + 1
            while j < n and above[j]:
                j += 1
            if (j - i) >= MIN_CONSECUTIVE:
                for k in range(i, j):
                    events.append({
                        "timestamp": enriched[k]["timestamp"],
                        "detector_type": "thermal_divergence",
                        "severity": "warning",
                        "residual_value": round(enriched[k]["delta_t_divergence"], 6),
                        "rule_triggered": f"delta_t_divergence>{TAU_THERMAL}x{MIN_CONSECUTIVE}",
                    })
            i = j

    # Detector 3: rolling PR CUSUM.
    cusum = 0.0
    for rec in enriched:
        valid = rec["poa_irradiance"] > G_MIN_CUSUM
        if valid:
            pr = min(max(rec["p_expected"] and (
                ((rec["delta_p_norm"] * rated_capacity_kw) + rec["p_expected"])
                / rec["p_expected"]
                if rec["p_expected"] > 1e-9 else 1.0), 0.0), 1.2)
            deviation = 1.0 - pr
            allowance = K_SIGMA * 0.05
            cusum = max(0.0, cusum + deviation - allowance)
        if cusum > H_THRESHOLD:
            events.append({
                "timestamp": rec["timestamp"],
                "detector_type": "rolling_cusum",
                "severity": "warning",
                "residual_value": round(cusum, 6),
                "rule_triggered": f"PR_CUSUM>{H_THRESHOLD}",
            })

    events.sort(key=lambda e: (e["timestamp"], e["detector_type"]))
    return events


def evaluate(csv_path: str | Path, rated_capacity_kw: float) -> dict:
    """Evaluate a telemetry file; return a JSON-serializable report dict."""
    rows = load_telemetry(csv_path)
    events = detect(rows, rated_capacity_kw)
    types = sorted({e["detector_type"] for e in events})
    critical = sum(1 for e in events if e["severity"] == "critical")
    warning = sum(1 for e in events if e["severity"] == "warning")
    return {
        "count": len(events),
        "critical": critical,
        "warning": warning,
        "detector_types": types,
        "anomalies": events,
        "rated_capacity_kw": rated_capacity_kw,
        "detector": "PhysicalHeuristicDetector",
    }


def _main(argv: list[str]) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="DER incident-triage offline evaluator")
    parser.add_argument("--telemetry", required=True, help="Path to telemetry CSV")
    parser.add_argument("--rated-capacity-kw", type=float, required=True)
    parser.add_argument("--json", action="store_true", help="Emit only JSON")
    args = parser.parse_args(argv)
    report = evaluate(args.telemetry, args.rated_capacity_kw)
    if args.json:
        print(json.dumps(report))
    else:
        print(f"count={report['count']} critical={report['critical']} warning={report['warning']}")
        print(f"detector_types={','.join(report['detector_types']) or '-'}")
        for e in report["anomalies"]:
            print(f"  - {e['timestamp']}  {e['detector_type']:>18}  {e['severity']:>8}  {e['residual_value']}")
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(_main(sys.argv[1:]))