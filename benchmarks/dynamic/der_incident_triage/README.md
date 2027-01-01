# DER Incident Triage

Identify and correctly classify operational anomalies in OEM/Huawei DER telemetry
(binary dropout, thermal divergence, PR CUSUM) using the `odse-mcp` MCP server,
under a fixed validation budget and risk-sensitive scoring.

## Benchmark summary

| | |
|---|---|
| **Task** | Given OEM DER telemetry and its rated capacity, determine which anomalies are present (timestamp, detector type, severity) and submit a triage decision that a downstream incident team can act on. |
| **Agent sees** | Telemetry CSV files (`examples/`), the rated capacity per case (5.5 kW), the `ConvertToODSE` / `DetectAnomalies` tool schemas, and an optional hourly weather file for `merge_asof`. |
| **Hidden from agent** | The ground-truth anomaly set per case and which cases are held out for evaluation. Hidden labels are never returned to the agent during a run. |
| **Action space** | `triage_case` (submit flagged anomalies with detector_type and severity), `request_weather_merge` (merge_asof of hourly weather), `convert_oem_feed` (convert raw OEM feeds). See `actionspace.json`. |
| **Budget and cost** | At most 3 `validation_runs`; `triage_case` costs 1 run each, conversion and weather merges are free. See `actioncost.json`. |
| **Scoring** | Primary metric `triage_f1` (higher is better); secondary metrics `critical_recall` and `false_positive_rate`. Ranking: higher `triage_f1`, then higher `critical_recall`, then lower `false_positive_rate`. |
| **Baselines** | Do-nothing submission scores 0.0; the full `PhysicalHeuristicDetector` reproduces ground truth exactly (F1 = 1.0). See `baseline_summary.json`. |
| **Environment** | Python >=3.10, no licensed software. Offline evaluator mirrors `odse.detectors.PhysicalHeuristicDetector`. Install: `python -m pip install -e .[dev]`. |

## Task details

DER (distributed energy resource) inverter telemetry — Huawei, Enphase and similar
OEM exports — is not a format power-system engineers consume directly. The
[`odse`](https://pypi.org/project/odse/) package normalizes OEM feeds into ODS-E
records and implements SEP-053 Level 2 anomaly detection via
`odse.detectors.PhysicalHeuristicDetector`. The [`odse-mcp`](https://github.com/AsobaCloud/odse-mcp)
server exposes two MCP tools:

- **`ConvertToODSE`** — convert raw OEM telemetry to ODS-E energy-timeseries records.
- **`DetectAnomalies`** — run `inject_physical_residuals` + `PhysicalHeuristicDetector`
  to emit `binary_dropout` (critical), `thermal_divergence` (warning) and
  `rolling_cusum` (warning) events.

This benchmark measures whether an agent can drive those tools to produce a correct,
risk-sorted triage of real telemetry under a limited validation budget.

## Scenario construction

The bundled cases are realistic synthetic ODS-E telemetry rows:

- `examples/noon_dropout.csv` — a midday generation dropout → 1 critical `binary_dropout`.
- `examples/multi_detector.csv` — dropout plus progressive under-production → 4 critical
  `binary_dropout` + 8 warning `rolling_cusum` events.
- `examples/thermal_divergence.csv` — sustained inverter-vs-Faiman thermal divergence →
  4 warning `thermal_divergence` events.
- `examples/hourly_weather.csv` — hourly `timestamp,temp` for `merge_asof` when ambient
  temperature is absent.

Each case is run at a fixed `rated_capacity_kw = 5.5`.

## Action space

See `actionspace.json`. The closed action set is:

- `triage_case` — the primary action. Submits a list of flagged anomalies, each with
  `timestamp`, `detector_type` and `severity`. A correct submission mirrors the detector
  output for that case.
- `request_weather_merge` — pre-processing; requests a backward `merge_asof` of an hourly
  weather file to supply `ambient_temperature_c`.
- `convert_oem_feed` — pre-processing; converts a raw OEM feed to ODS-E before triage.

Locked / out-of-scope: detector thresholds and physics are fixed (those of
`PhysicalHeuristicDetector`); the agent may not access hidden labels or submit for
telemetry outside the provided cases.

## Cost model

See `actioncost.json`. Cost unit is `validation_runs`. `triage_case` costs 1 run;
conversion and weather merges cost 0. Budget: 3 runs total. Invalid submissions consume
budget.

## Scoring

Primary metric `triage_f1` is computed over the union of the provided cases:

- True positives: flagged (timestamp, detector_type) pairs that match ground truth.
- False positives: flagged pairs not present in ground truth.
- False negatives: ground-truth pairs the agent did not flag.
- Severity mismatches (e.g. flagging a `warning` as `critical`) are treated as a false
  positive + false negative pair (they are distinct alarm records).

Secondary metrics:

- `critical_recall`: fraction of ground-truth `critical` events the agent flagged.
- `false_positive_rate`: flagged-but-incorrect pairs divided by total ground-truth pairs.

Ranking rule (see `benchmark.json`): higher `triage_f1` → higher `critical_recall` →
lower `false_positive_rate` → lower validation runs used.

## Install

```bash
python -m pip install -e .[dev]
```

No third-party runtime dependencies (stdlib only). `pytest` is installed by the
`[dev]` extra for tests.

## Run and evaluate

```bash
# Evaluate a single case (offline evaluator; mirrors the odse detector)
python3 evaluator.py --telemetry examples/noon_dropout.csv --rated-capacity-kw 5.5
python3 evaluator.py --telemetry examples/multi_detector.csv --rated-capacity-kw 5.5 --json
```

## Results

See `baseline_summary.json`:

- Do-nothing submission: `triage_f1 = 0.0`.
- `PhysicalHeuristicDetector` (via `odse-mcp`): reproduces ground truth exactly
  (`triage_f1 = 1.0`) on the bundled cases.

## Limitations

- The bundled `evaluator.py` is an offline mirror of
  `odse.detectors.PhysicalHeuristicDetector` (same physics and thresholds) so tests run
  without `odse`. For the authoritative detector run, deploy the `odse-mcp` server and
  call `DetectAnomalies`; the held-out cases in a full evaluation use the same generator.
- **Real-parity coverage (`tests/test_odse_parity.py`):** the offline evaluator is
  validated against the *real* `odse.detectors.PhysicalHeuristicDetector` (validated with
  `odse` version `0.12.0`) on the local, private Sibaya telemetry dataset. Run those
  parity tests with:
  `SIBAYA_DATA_PATH=<path-to>/sibaya_telemetry.csv pytest tests/test_odse_parity.py -v`
  (they `pytest.importorskip("odse")` and skip when `SIBAYA_DATA_PATH` is unset, so
  offline CI without `odse`/the dataset stays green). On single-asset windows the offline
  evaluator exactly matches the authoritative detector (zero missed anomalies, zero
  phantom alarms); on multi-asset frames the offline evaluator uses a single shared CUSUM
  state and therefore emits additional `rolling_cusum` alarms — a known, pinned boundary
  (`test_multi_asset_cusum_boundary_is_pinned`). For multi-asset production scoring,
  prefer the authoritative `odse` detector or the `odse-mcp` `DetectAnomalies` tool.
- The synthetic cases are deterministic and fixed-seed; they are designed to exercise
  each detector branch, not to represent a specific real incident.

## Citation

```
PowerAgentBench, DER Incident Triage benchmark (odse-mcp), task_id dynamic_der_incident_triage_sibaya.
```