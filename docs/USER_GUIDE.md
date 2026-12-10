# Model and file guide

## Wind and geometry

Coordinates are local Cartesian coordinates in metres. The default convention is x east, y north and z upward. A meteorological wind direction of 270° comes from the west and moves toward positive x on this grid. The optional `wind.grid_x_bearing_deg` rotates the relationship between model coordinates and bearings. Use the same frame for sources, obstacles and receptors.

`boxes` entries represent solids from the ground to the stated height. The model rasterizes solids on the specified grid and projects the wind to enforce continuity in the fluid cells. Near obstacles, a finer grid can change the effective blockage and resolved wake. Document and test grid, time step and input sensitivities before using the results at a real site.

## Source and time

The examples use cryogenic feed. This path accepts an upstream pressure and temperature, or a supplied upstream enthalpy, with a release rate history. Define `source.times_s` as strictly increasing edges, and provide one `rates_kg_s` entry per interval. `vapor_xyz_m` defines the release location in model coordinates. For a known downstream gas history use `source.mode = "prescribed_vapor"` and the corresponding vapor thermodynamic inputs. A prescribed vapor source excludes pool and flash parameters. Source, pool and optional jet fields in the [synthetic input](../examples/synthetic_hydrogen.json) and [obstacle inputs](../examples/obstacles/inputs) show complete configurations.

Output windows use simulation seconds. The internal time step can be smaller than `max_step_s` due to stability and event boundaries. Compare outputs with measured windows on the same clock and account for sensor response independently.

## Concentration and alarms

`h2_volpct_from_mean` is a derived thermodynamic diagnosis of the averaged state. The array order is `[time, z, y, x]`. Binary arrays in the exchange use the byte order, shape, units and hashes declared by their manifest. Solid and missing samples remain identifiable. Use the [standalone reference reader](../examples/read_dt_exchange.py) to validate the exchange before feeding it to another system. The exchange schema identifiers retain the names used in the independent prototype so existing readers can accept the same file contract.

Receptors can average over a specified volume. They can also report interpolated point diagnostics or use an optional first-order response. A receptor threshold crossing and a colored contour in the same frame may operate on different spatial supports. Record the time window, support and detection policy in any downstream comparison. Consult the [validation notes](VALIDATION.md) before interpreting false alarms or low-concentration regions.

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
