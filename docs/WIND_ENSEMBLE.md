# Observed-wind ensemble updates

Supply recent wind observations as JSON pairs of speed in m/s and the
meteorological azimuth the wind comes from. Use the reference height in
the case file. A group keeps the speed and direction together and selects
a real measured vector near its center. Its weight is the fraction of
recent observations assigned to the group. Every member uses the same
geometry, source, simulation duration and output intervals. Confidence in
the predicted exceedance requires independent evaluation of input and
model uncertainty.

```powershell
swiftflow-dispersion-ensemble case.json recent-wind.json forecast.npz --members 5 --workers 5
```

The `.npz` contains the model time bounds, coordinates or receptor IDs,
member inputs and weights, and weighted P10/P50/P90 concentrations. The
`__probability_at_least_4volpct` array is the sum of member weights whose
prediction reaches 4 vol%, divided by the valid member weight. Its
companion `__weight_coverage` reports that denominator. Set
`output_mode` to `receptors` for telemetry, `field` for the full 3D time
series, or `latest` for the last 3D interval and the full receptor history.
In `latest` mode the ensemble NPZ uses `time_bounds_s` for the 3D interval
and `receptor_time_bounds_s` for receptor statistics. The ensemble grid
contains concentration percentiles and exceedance probabilities. The
single-scenario reader `read_latest_field` reads individual forecast
previews.

To avoid worker startup and recreate only changing numerical coefficients,
reuse a site session across updates:

```python
from swiftflow_dispersion.ensemble import WindEnsembleSession

with WindEnsembleSession(case, workers=5) as session:
    session.refresh(recent_wind, "sensor-update.npz", output_mode="receptors")
    session.refresh(new_recent_wind, "field-update.npz", output_mode="field")
```

Each refresh solves the case horizon for its snapshot of the observed wind
distribution. It does not advance prior plume state. A session retains
the fixed grid and pressure matrix pattern. Unit mobility also reuses the
numeric matrix and diagonal preconditioner. A model with directional
mobility updates coefficients and the diagonal while preserving the
sparsity pattern. Parallel workers keep their own reusable plan.

## Latency check

The latency example used real one-second wind observations from PRESLHY
Trial 10. Ten successive observation windows each formed a five-member
ensemble for the same 40 × 24 × 12 synthetic two-obstacle facility, over a
5 s simulation horizon. The measurements below are warm update wall times,
including all five solves, aggregation and the local NPZ write.

| Workers | Receptor P50 / P95 | 3D field P50 / P95 |
| --- | ---: | ---: |
| 1 | 0.403 / 0.417 s | 0.483 / 0.502 s |
| 5 | 0.110 / 0.127 s | 0.165 / 0.194 s |

Both process counts produced exactly equal arrays across all matching
updates. The first receptor updates took 2.10 s and 3.04 s respectively.
Warm calculations met the one-second observation cadence on this case.
Site telemetry transport and the 3D client display were outside the wall
time measured here. A pressure-only sequence using 30 recorded wind
samples took 1.378 s with rebuilding and 1.222 s with reuse; the compared
face-velocity arrays were identical.

## Six-case execution-time comparison

The same six hydrogen configurations used a 64 × 48 × 36 grid with
1 × 1 × 0.75 m spacing, a 30 s horizon and one 3D concentration export
per second. Times are elapsed seconds for the full batch, including
worker startup and local files, measured once per configuration with
one compute thread per worker.

| Engine | One process | Five processes |
| --- | ---: | ---: |
| PlumeSwift | 138.40 s | 40.24 s |
| SwiftFlow Dispersion 0.1.0a3, public wheel | 50.19 s | 22.92 s |
| SwiftFlow Dispersion, updated checkout | 49.43 s | 22.84 s |

All engines returned the same grid and concentration output end times.
Each engine used its native archive layout. SwiftFlow's additional
diagnostic fields were included. For the public wheel and updated
checkout, every array was exactly equal with the default physics at both
process counts over all six cases. This steady-wind batch measures the
default path. The repeated-wind measurements above exercise reuse.
