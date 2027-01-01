"""Real-parity tests: offline `evaluator.py` vs `odse.detectors.PhysicalHeuristicDetector`.

These tests prove that the offline stdlib-only `evaluator.py` is a faithful mirror of the
authoritative `odse` detector on the real, local Sibaya telemetry dataset
(`/Users/shingi/Workbench/platform/services/anomalyModelService/harvard_phase1/sibaya_telemetry.csv`).

They are intentionally *opt-in* so the benchmark's offline CI stays green:
  - they `pytest.importorskip("odse")` and skip when `odse` is not installed;
  - they skip when `SIBAYA_DATA_PATH` is not set (external CI without the private dataset).

When both `odse` and `SIBAYA_DATA_PATH` are available, the tests run the *real*
`odse.physics.inject_physical_residuals` + `odse.detectors.PhysicalHeuristicDetector`
on the *real* Sibaya telemetry and assert exact event-set parity with the offline
`evaluator.py` detector, covering:
  - a real midday anomaly window (binary_dropout critical + rolling_cusum warning), and
  - a clean nighttime hard-negative window (zero events, zero false positives).

They also pin the known multi-asset CUSUM boundary: the offline evaluator uses a single
shared CUSUM state (and therefore emits phantom `rolling_cusum` alarms on multi-asset
frames), whereas the authoritative `odse` detector keys CUSUM state per `asset_id`.

Never reads or commits raw Sibaya rows into the repo: this module only *streams* the
local CSV at test time.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import pytest

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_DIR))

# Import the offline evaluator (stdlib-only mirror of the odse detector).
from evaluator import detect as offline_detect  # noqa: E402

# The authoritative detector lives in the `odse` package; skip the module if absent.
odse = pytest.importorskip("odse", reason="parity tests require the `odse` package")

from odse.detectors import PhysicalHeuristicDetector  # noqa: E402
from odse.physics import inject_physical_residuals  # noqa: E402

SIBAYA_DATA_PATH = os.environ.get("SIBAYA_DATA_PATH", "").strip()
RATED_CAPACITY_KW = 5.5

# Canonical ODS-E column names the evaluator and odse both understand.
_ODSE_COLUMN_MAP = {
    "power": "kW",
    "irradiance": "poa_irradiance",
    # `temperature` in the Sibaya feed is ambient (not an inverter temperature);
    # rename it so neither implementation misinterprets it as an inverter-temp column.
    "temperature": "ambient_temperature_c",
    "wind_speed": "wind_speed_ms",
}


def _require_sibaya() -> None:
    if not SIBAYA_DATA_PATH:
        pytest.skip(
            "SIBAYA_DATA_PATH not set; parity tests require the real local "
            "sibaya_telemetry.csv path to run (skipped to keep offline CI green)."
        )
    if not Path(SIBAYA_DATA_PATH).is_file():
        pytest.skip(f"SIBAYA_DATA_PATH points to a missing file: {SIBAYA_DATA_PATH}")


def _load_asset_window(asset_id: str, date_str: str, hour_min: int, hour_max: int) -> pd.DataFrame:
    """Stream the real Sibaya CSV and return a single-asset, single-day window.

    `hour_max` <= `hour_min` is interpreted as a midnight-wrapping night window
    (e.g. hour_min=20, hour_max=6 -> hour >= 20 OR hour < 6).
    """
    _require_sibaya()
    df = pd.read_csv(
        SIBAYA_DATA_PATH,
        usecols=["asset_id", "timestamp", "power", "irradiance", "temperature", "wind_speed"],
        parse_dates=["timestamp"],
    )
    day = pd.Timestamp(date_str).date()
    hour = df["timestamp"].dt.hour
    if hour_max <= hour_min:
        hour_mask = (hour >= hour_min) | (hour < hour_max)
    else:
        hour_mask = (hour >= hour_min) & (hour < hour_max)
    sub = df[
        (df["asset_id"] == asset_id)
        & (df["timestamp"].dt.date == day)
        & hour_mask
    ].reset_index(drop=True)
    return sub


def _normalized_rows(sub: pd.DataFrame) -> pd.DataFrame:
    """Rename OEM columns -> canonical ODS-E columns identically for both implementations."""
    return sub.rename(columns=_ODSE_COLUMN_MAP)


def _offline_event_set(sub: pd.DataFrame) -> set[tuple[str, str, str]]:
    """Run the offline stdlib evaluator on the window; return (ts, type, severity) tuples."""
    sub = _normalized_rows(sub)
    rows = [
        {
            "timestamp": row["timestamp"].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "poa_irradiance": float(row["poa_irradiance"]),
            "ambient_temperature_c": float(row["ambient_temperature_c"]),
            "kW": float(row["kW"]),
            "wind_speed_ms": float(row["wind_speed_ms"]),
        }
        for _, row in sub.iterrows()
    ]
    events = offline_detect(rows, RATED_CAPACITY_KW)
    return {(e["timestamp"], e["detector_type"], e["severity"]) for e in events}


def _odse_event_set(sub: pd.DataFrame) -> set[tuple[str, str, str]]:
    """Run the real odse detector on the window; return (ts, type, severity) tuples."""
    sub = _normalized_rows(sub).copy()
    enriched = inject_physical_residuals(sub, rated_capacity_kw=RATED_CAPACITY_KW)
    detector = PhysicalHeuristicDetector(rated_capacity_kw=RATED_CAPACITY_KW).fit(enriched)
    events_df = detector.detect(enriched)

    def _ts(value) -> str:
        try:
            return pd.Timestamp(value).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (TypeError, ValueError):
            return str(value)

    if len(events_df) == 0:
        return set()
    return {
        (_ts(row["timestamp"]), str(row["detector_type"]), str(row["severity"]))
        for _, row in events_df.iterrows()
    }


def _assert_parity(asset_id: str, date_str: str, hour_min: int, hour_max: int) -> None:
    sub = _load_asset_window(asset_id, date_str, hour_min, hour_max)
    assert len(sub) > 0, (
        f"no Sibaya rows found for {asset_id} on {date_str} {hour_min:02d}:00-"
        f"{hour_max:02d}:00; dataset may have changed"
    )
    offline_events = _offline_event_set(sub)
    odse_events = _odse_event_set(sub)
    missing = odse_events - offline_events  # anomalies odse found that the evaluator missed
    extra = offline_events - odse_events    # phantom alarms the evaluator emitted
    assert missing == set(), (
        f"offline evaluator MISSED real anomalies odse detected for {asset_id} "
        f"{date_str} {hour_min:02d}:00-{hour_max:02d}:00: {sorted(missing)[:10]}"
    )
    assert extra == set(), (
        f"offline evaluator EMITTED phantom alarms odse did not detect for {asset_id} "
        f"{date_str} {hour_min:02d}:00-{hour_max:02d}:00: {sorted(extra)[:10]}"
    )


# --- real-anomaly window (midday generation) parity -------------------------


@pytest.mark.parametrize(
    "asset_id",
    ["INV-1000000054495190", "INV-1000000054495191", "INV-1000000054495192"],
)
def test_midday_single_asset_matches_odse(asset_id: str) -> None:
    """Offline evaluator must exactly match the real odse detector on a real
    midday window (binary_dropout critical + rolling_cusum warning)."""
    # INV-1000000054495190 on 2025-03-21 06:00-17:00 has 132 binary_dropout events
    # and 2 rolling_cusum events (134 total). All three parametrized assets have
    # real midday anomalies on 2025-03-21.
    _assert_parity(asset_id, "2025-03-21", 6, 17)


def test_midday_event_types_cover_real_anomalies() -> None:
    """Ensure the midday window actually produces real (non-empty) binary_dropout
    critical events so this parity test is meaningful (not vacuously green)."""
    sub = _load_asset_window("INV-1000000054495190", "2025-03-21", 6, 17)
    events = _odse_event_set(sub)
    assert len(events) >= 130, (
        f"expected a real-anomaly window with many events; got {len(events)} "
        "(dataset or timestamps changed)"
    )
    types = {t for _, t, _ in events}
    assert "binary_dropout" in types, "midday window must contain real binary_dropout events"


# --- clean hard-negative window (nighttime) parity --------------------------


@pytest.mark.parametrize(
    "asset_id",
    ["INV-1000000054495190", "INV-1000000054495193", "INV-1000000054495194"],
)
def test_nighttime_single_asset_matches_odse(asset_id: str) -> None:
    """Offline evaluator and real odse detector must both emit ZERO events on a
    clean nighttime window (no missed anomalies, no phantom false positives)."""
    sub = _load_asset_window(asset_id, "2025-03-21", 20, 6)
    assert len(sub) > 0, f"no Sibaya rows found for {asset_id} on 2025-03-21 (night)"
    offline_events = _offline_event_set(sub)
    odse_events = _odse_event_set(sub)
    assert offline_events == set(), (
        f"offline evaluator emitted false positives on a clean night window "
        f"for {asset_id}: {sorted(offline_events)[:10]}"
    )
    assert odse_events == set(), (
        f"real odse detector emitted events on a clean night window "
        f"for {asset_id}: {sorted(odse_events)[:10]}"
    )
    assert offline_events == odse_events


# --- pin the known multi-asset CUSUM boundary ------------------------------


def test_multi_asset_cusum_boundary_is_pinned() -> None:
    """Document and pin the single-shared-CUSUM-state divergence between the offline
    evaluator and the authoritative per-asset odse detector.

    The offline evaluator.py computes CUSUM across the whole frame with ONE cumulative
    state (ignoring asset_id), so on a multi-asset frame it accumulates CUSUM across
    asset boundaries and emits phantom `rolling_cusum` warnings. The authoritative
    odse RollingCUSUMDetector keys CUSUM state per asset_id and therefore does not.

    This test asserts the evaluator emits MORE `rolling_cusum` events than odse on a
    multi-asset frame (the documented, reproducible divergence) so that any future
    change that 'fixes' the evaluator (or odse) in a way that alters this boundary is
    surfaced here.
    """
    _require_sibaya()
    df = pd.read_csv(
        SIBAYA_DATA_PATH,
        usecols=["asset_id", "timestamp", "power", "irradiance", "temperature", "wind_speed"],
        parse_dates=["timestamp"],
    )
    day = pd.Timestamp("2025-03-21").date()
    sub = df[df["timestamp"].dt.date == day].reset_index(drop=True)
    assert sub["asset_id"].nunique() >= 2, (
        "multi-asset boundary test requires >=2 assets on 2025-03-21; "
        "dataset may have changed"
    )
    sub = _normalized_rows(sub)

    # Offline evaluator (single shared CUSUM state) -> count rolling_cusum events.
    rows = [
        {
            "timestamp": row["timestamp"].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "poa_irradiance": float(row["poa_irradiance"]),
            "ambient_temperature_c": float(row["ambient_temperature_c"]),
            "kW": float(row["kW"]),
            "wind_speed_ms": float(row["wind_speed_ms"]),
        }
        for _, row in sub.iterrows()
    ]
    offline_events = offline_detect(rows, RATED_CAPACITY_KW)
    offline_cusum = sum(1 for e in offline_events if e["detector_type"] == "rolling_cusum")

    # Authoritative odse (per-asset CUSUM state) -> count rolling_cusum events.
    enriched = inject_physical_residuals(sub.copy(), rated_capacity_kw=RATED_CAPACITY_KW)
    detector = PhysicalHeuristicDetector(rated_capacity_kw=RATED_CAPACITY_KW).fit(enriched)
    events_df = detector.detect(enriched)
    odse_cusum = (
        int((events_df["detector_type"] == "rolling_cusum").sum()) if len(events_df) else 0
    )

    # The documented divergence: evaluator accumulates CUSUM across assets and thus
    # produces MORE rolling_cusum alarms than the authoritative per-asset odse detector.
    assert offline_cusum > odse_cusum, (
        "expected the offline evaluator to emit MORE rolling_cusum events than odse on a "
        f"multi-asset frame (single shared CUSUM state). evaluator={offline_cusum} odse={odse_cusum}. "
        "If this changed, the evaluator/odse CUSUM boundary was altered — update this test."
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))