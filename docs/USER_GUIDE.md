# Model and file guide

## Wind and geometry

Coordinates are local Cartesian coordinates in metres. The default convention is x east, y north and z upward. A meteorological wind direction of 270° comes from the west and moves toward positive x on this grid. The optional `wind.grid_x_bearing_deg` rotates the relationship between model coordinates and bearings. Use the same frame for sources, obstacles and receptors.

`boxes` entries represent solids from the ground to the stated height. The model rasterizes solids on the specified grid and projects the wind to enforce continuity in the fluid cells. Near obstacles, a finer grid can change the effective blockage and resolved wake. Document and test grid, time step and input sensitivities before using the results at a real site.

## Source and time

The examples use cryogenic feed. This path accepts an upstream pressure and temperature, or a supplied upstream enthalpy, with a release rate history. Define `source.times_s` as strictly increasing edges, and provide one `rates_kg_s` entry per interval. `vapor_xyz_m` defines the release location in model coordinates. For a known downstream gas history use `source.mode = "prescribed_vapor"` and the corresponding vapor thermodynamic inputs. A prescribed vapor source excludes pool and flash parameters. Source, pool and optional jet fields in the [synthetic input](../examples/synthetic_hydrogen.json) and [obstacle inputs](../examples/obstacles/inputs) show complete configurations.

For a time-dependent evaporating jet, `source.flash_inlet_by_interval` accepts one entry per value in `source.rates_kg_s`. Use a record with `pressure_pa` and `temperature_k` for a measured inlet state, or a record with `pressure_pa` and `enthalpy_j_kg` for a known inlet enthalpy. A null entry uses the source-level flash settings. An interval enthalpy requires isenthalpic expansion. Use the same thermodynamic reference as the fluid property library for every enthalpy value.

For integral jets with grid transport, `source.jet.thermal_lewis_number` optionally controls the spread of cold enthalpy at handoff. The default is 1.0. [Separate thermal spreading](JET_THERMAL_MIXING.md)

To test radial variation in a dry, time-dependent integral jet, set `source.jet.radial_two_zone` to `true`. This experimental option is off by default and takes a uniform input footprint. It reconstructs a hydrogen-rich core and an air-rich annulus from the integrated section state, samples their individual concentrations and temperatures before handoff, and transfers the same total vapor and cold enthalpy to the transport grid. The option uses the existing bulk evaporation and trajectory equations. It can be combined with `source.jet.couple_droplet_entrainment` when the finite-rate droplet pathway is enabled.

For a retained ground jet, `source.jet.wall_section = "area"` tests a continuous wall-bounded section. Before the centerline reaches the ground, the radius grows just enough to preserve the computed jet area above the ground. `"area_and_entrainment"` also scales the incoming air rate by the exposed perimeter. Both options keep the original ground-contact criterion. They are experimental and are disabled when the key is absent. Use either option with the bulk radial profile and the centerline-based ground-contact criterion.

With a dry, wall-bounded jet, `source.jet.edge_mixing = true` enables an experimental compact parabolic profile for hydrogen and sensible enthalpy. The profile conserves integrated hydrogen and sensible cold power while reducing hydrogen concentration toward the outer edge. It uses a uniform input footprint and requires `source.jet.wall_section`. The scalar support radius is scaled by the disk second moment. The integrated bulk trajectory and evaporation still come from the jet model.

For a time-dependent grid jet, `developing_vertical_mixing: true` tests progressive scalar mixing after handoff. Newly injected vapor uses the baseline vertical diffusivity. The remaining undeveloped share travels with the vapor and relaxes at a local rate Kz/R², where R is the release-weighted RMS handoff radius. The additional conservative vertical exchange approaches a neutral scalar Schmidt number of 0.7 as the plume develops. This experimental option uses direct jet vapor, compiled upwind transport and explicit vertical diffusion. It leaves horizontal diffusivity and the jet solver unchanged.

With `source.jet.wall_section = "area"`, `source.jet.arc_wind_intake = true` tests entrainment integrated over each exposed arc. It evaluates relative velocity at each arc height using the case roughness and a nozzle-referenced logarithmic wind profile. It admits no intake through buried arcs. Setting `source.jet.audit_entrainment = true` records section air provenance and hydrogen evaporation in the integral solver result without changing the equations. The lower and upper arcs are separated at the exposed area's centroid. The standard uniform intake's below-ground share is a geometric attribution of its original bulk calculation.

Set `source.jet.taper_probe_edge` to `true` to blend the unresolved jet observation with the grid value over its cross-section. The jet weight is one on the axis and decreases as one minus squared normalized radius. This sensor option leaves the flow and source distributions unchanged. With this option, the output jet time fraction includes the spatial weight. To test source placement separately, `source.jet.handoff_deposition = "linear"` distributes each handoff quadrature sample across neighboring fluid cell centers.

Set `source.jet.transfer_vertical_momentum` to `true` for an experimental transfer of the free jet's vertical excess momentum at handoff. This requires `source.jet.time_dependent_handoff = true` and a positive `plume_coupling.momentum_decay_s`. The transfer uses the velocity relative to the wind at the receiving location and the combined gas mass flow of hydrogen and entrained air. Wall impact and ground-attached handoffs still transfer horizontal momentum. The default is `false`. The summary reports the source impulse and the transport balance in `momentum_emitted_ns` and `momentum_balance_error_ns`.

With `wind.periods`, set `mean_jet_crossflow` or `mean_transport_advection` at the case root to diagnose the effect of removing wind variability from one part of the model. Each option replaces the corresponding wind's face fluxes with their duration-weighted mean for the simulation. Original weather boundaries and scalar diffusivities are retained. `mean_jet_crossflow` requires a dynamic jet and also applies to its post-handoff droplet tracking if enabled. A prescribed nozzle crossflow still supplies the nozzle value. `mean_transport_advection` uses the original jet and direct source schedules when used by itself. Both settings default to `false`.

Set `source.jet.smooth_probe_handoff` to `true` to apply a continuous transition at the jet radius and over the final jet radius measured along the centreline. Where jet parcels overlap, the highest spatial weight supplies both hydrogen concentration and temperature. The point observation mixes mole fractions and dry-mixture sensible enthalpy at each subinterval before calculating the mean temperature. The option changes probe outputs only. It takes precedence over `taper_probe_edge` when both are set.

Set `source.jet.handoff_radial_samples` and `source.jet.handoff_angular_samples` to positive integers to test the area quadrature resolution. The defaults are 8 and 32. Increasing these values refines the integration of the release cross-section on the existing transport grid. Set `source.jet.audit_handoff_footprint` to `true` to include `deposited_footprint` in each applicable `jet_handoff` state in the run summary. The audit reports vapor mass in kilograms and cold-enthalpy deficit in joules. For each quantity it also reports the cell-center centroid, standard deviation along each grid axis, and the fraction deposited in the lowest fluid layer of the grid. Cold-only sources contribute to the cold deficit budget.

For downward cryogenic spills, a time-dependent jet can route residual droplets to a variable-area pool. [Downward spray and spreading pool](DOWNWARD_SPRAY_AND_POOL.md)

With `source.jet.post_handoff_spray` enabled, set `source.jet.post_handoff_spray_audit` to `true` to report the residual liquid mass, airborne vapor within and after the output horizon, ground interception, and unresolved liquid. The summary stores these masses in kilograms under `post_handoff_spray.mass_partition_kg`. Ground interception includes liquid already at the ground on handoff and does not imply that a pool captured it.

For passive tracers near thin or oblique obstacles, the experimental geometry API preserves the open cut faces and separated fluid paths. [Cut-cell geometry and obstacle wakes](CUT_CELL_WAKES.md)

For a fast forecast over multiple wind observations, use the observed-wind ensemble command or keep a site session open across updates. [Observed-wind ensemble updates](WIND_ENSEMBLE.md)

In coupled cryogenic cases, set top-level `feedback_lookup` and `extend_feedback_to_source` to `true` to include the coldest source enthalpy in the feedback table. A jet can carry cold enthalpy from entrained air as well as hydrogen. When the table covers that range, the solver can interpolate more of its temperature and density queries during transport. Queries outside the table and queries with invalid interpolation corners still use the equation of state. Output diagnostics also use the equation of state. The range extension is opt-in. It helps when the unextended table sends substantial work back to the equation of state. Passive runs without thermodynamic feedback do not query the table. Compare receptor concentrations, temperatures, threshold crossings and mass and energy balance against your reference case before choosing the setting for a different source or atmosphere.

Output windows use simulation seconds. The internal time step can be smaller than `max_step_s` due to stability and event boundaries. Compare outputs with measured windows on the same clock and account for sensor response independently.

## Concentration and alarms

`h2_volpct_from_mean` is a derived thermodynamic diagnosis of the averaged state. The array order is `[time, z, y, x]`. Binary arrays in the exchange use the byte order, shape, units and hashes declared by their manifest. Solid and missing samples remain identifiable. Use the [standalone reference reader](../examples/read_dt_exchange.py) to validate the exchange before feeding it to another system. The exchange schema identifiers retain the names used in the independent prototype so existing readers can accept the same file contract.

Receptors can average over a specified volume. They can also report interpolated point diagnostics or use an optional first-order response. A receptor threshold crossing and a colored contour in the same frame may operate on different spatial supports. Record the time window, support and detection policy in any downstream comparison. Consult the [validation notes](VALIDATION.md) before interpreting false alarms or low-concentration regions.

For obstacle cases with repeated wind directions at different speeds, set `wind.reuse_speed_projection` to `true` to reuse the projected unit-speed wind for each exact direction. This applies to the built-in obstacle wake models with a single neutral logarithmic inlet profile. Wind mixing coefficients still use each interval's actual speed. Each new direction gets its own solution. Intervals with lower-height wind observations use the full projection for their measured profile.

## Latest 3D frame for digital twins

Set `"output_mode": "latest"` to write a standalone preview directly from the solver when the viewer needs one 3D frame and the sensor history. The solver advances through every requested time interval. It diagnoses the entire grid in the last interval and samples only receptor support in the earlier intervals. The preview contains the final concentration and temperature volumes, the grid and solid mask, and the final interval's 4 vol% volume. Request field mode for the full 3D time history and its peak or exposure-duration statistics.

Use the same scenario command with the new output mode. `read_latest_field` reads the resulting NPZ. When the case defines sensors, the NPZ also includes the usual `receptor_*` arrays and `receptor_time_bounds_s`, the full `[n_intervals, 2]` receptor clock. The preview's `time_bounds_s` is the two-value interval for its 3D frame. The full-history `--exchange-dir` export requires field mode.

Set `"include_latest_frame": true` in a field-output scenario to store the last concentration and temperature volumes as two separate NPZ members. The complete time series is still available under the existing field names. The option defaults to `false`. Set `"output_compression_level": 1` if faster writes are preferable for your measured file-size and transfer limits.

```python
from swiftflow_dispersion.exchange import read_latest_field

frame = read_latest_field("field.npz")
concentration = frame["h2_volpct_from_mean"]  # vol%, [z, y, x]
temperature = frame["temperature_k"]        # K, [z, y, x]
start_s, end_s = frame["time_bounds_s"]
volume_m3 = frame["volume_above_4volpct_m3"]
```

The reader also returns the `x`, `y` and `z` cell-centre coordinates in metres, the `solid` Boolean mask and `grid_x_bearing_deg` measured clockwise from north. Fields represent the last saved interval using the normal scenario output semantics. For older full-field archives in the standard SwiftFlow array layout, the reader keeps just the final concentration and temperature volumes in memory. Compressed members still require sequential decompression through earlier frames. Use the preview option for repeated requests or remote transfer.

Scenario and wind ensemble NPZ outputs appear at their requested path after the archive has been closed. Consumers polling for a new named result can open it as soon as it appears on the local filesystem. Each output is created once. Concurrent runs that use the same destination receive `FileExistsError` after one completes publication. Windows uses a same-volume rename. On POSIX, the output directory must support hard links for publication. This guarantees that the name exposes a complete archive during normal operation, with no power-loss durability guarantee.

Use `export_latest_field` when a remote viewer needs a small standalone file. On the machine holding the completed archive, run the following code. Serve the resulting preview as one binary response. The reader accepts the preview with the same return values as the original archive. The export replaces the target file atomically, so readers see a complete frame when a preview is refreshed. Windows readers can briefly hold a handle that prevents replacement. The exporter stages the new preview once and retries those errors for up to 0.25 seconds by default. Set `replace_timeout_s=0` for immediate failure, or adjust the timeout to the viewer cadence. If the destination stays locked, the caller receives `PermissionError` and the previous preview remains readable.

```python
from swiftflow_dispersion.exchange import export_latest_field, read_latest_field

export_latest_field("field.npz", "latest.npz")
frame = read_latest_field("latest.npz")
```

When the viewer refreshes more slowly than the model saves, aggregate the saved frames for each display window. The union identifies cells where at least one saved interval mean reached 4 vol%. The duration field sums only the intervals that reached the threshold in each cell. Use the duration field for time-weighted statistics and the union to display the full area affected during the window.

```python
import numpy as np
from swiftflow_dispersion.exchange import summarize_threshold_window

with np.load("field.npz", allow_pickle=False) as result:
    exposure = summarize_threshold_window(
        result["h2_volpct_from_mean"][:5], result["time_bounds_s"][:5], result["solid"]
    )
    affected = exposure["ever"]           # Boolean, [z, y, x]
    duration_s = exposure["duration_s"]   # seconds, [z, y, x]
```

This calculation requires consecutive saved intervals and finite fluid-cell concentrations. Each interval is classified using its mean. To resolve shorter events, save shorter model intervals.

## Module guide

| Modules | Purpose | Principal inputs and outputs |
| --- | --- | --- |
| `__main__`, `batch` | Single-case and parallel batch commands | Scenario JSON or manifest → NPZ field, per-case summary and optional exchange |
| `scenario` | Assemble and run a hydrogen scenario | Grid, weather, release, transport and receptor settings → calculation summary and selected outputs |
| `wind`, `mixing` | Rasterize structures, diagnose wake and wind, estimate diffusion | Grid, rectangular solids, wind observations and surface input → face winds, solid mask and diffusivities |
| `transport`, `plume` | Advance passive and coupled tracers | Face winds, diffusion, sources, time controls and feedback → interval means and conservation ledgers |
| `fast_flux` | Acceleration kernels used by grid transport | Tracer arrays, face coefficients and time steps → updated tracers and flux accounting |
| `particles`, `particle_kernel` | Optional stochastic cell-to-cell transport | Face rates, source history, particle count and seed → interval concentrations and mass accounting |
| `cryogenic`, `jet`, `spray`, `source_geometry` | Flash, pool evaporation, jet handoff and source placement | Upstream conditions, geometry, wind and rates → vapor source histories, enthalpy and grid weights |
| `moisture`, `fast_moisture`, `feedback_table` | Mixture thermodynamics and lookup acceleration | Hydrogen and cold content, pressure, temperature and humidity → concentration, temperature, density and water states |
| `receptors`, `jet_receptors`, `alarm_evidence` | Receptor averaging, jet exposure and optional sensor-evidence processing | Receptor supports, concentration fields, windows and optional observations → sampled series and threshold diagnostics |
| `exchange` | Digital-twin export | Field NPZ and run metadata → manifest, diagnostics and binary arrays |
| `__init__` | Public transport imports | Exposes grid and history types and common transport entry points |
