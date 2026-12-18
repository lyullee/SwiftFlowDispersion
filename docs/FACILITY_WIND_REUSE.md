# Reuse stationary facility winds

SwiftFlow can prepare the face-normal air velocities once and use them for
multiple leak scenarios on the same facility grid. A cache stores a schema
version, the exact geometry and meteorology key, the three Cartesian face
arrays, and optional scalar diffusivity. The key includes cell counts and
spacing, obstacle boxes, wind direction and speed, and mixing settings. Source
parameters and simulation duration can vary. The cache checks finite values,
solid-face closure, and local flux continuity when loaded.

## Prepare and reuse a wind

Run a case once to build and save the native stationary wind.

~~~shell
swiftflow-dispersion field-first.npz --case initial.json --save-wind-cache facility-wind.npz
swiftflow-dispersion field-other.npz --case other-release.json --wind-cache facility-wind.npz
~~~

A batch manifest can use the same cache across input files. Paths are resolved
relative to the manifest. Workers reuse a recently loaded cache in memory.

~~~json
[
  {"id": "small-release", "input": "small.json", "wind_cache": "facility-wind.npz"},
  {"id": "large-release", "input": "large.json", "wind_cache": "facility-wind.npz"}
]
~~~

~~~shell
swiftflow-dispersion-batch scenarios.json facility-output --workers 5 --profile
~~~

For CFD import, use `PreparedWind.from_case(case, FaceWind(u, v, w), mixing)`.
The face arrays are in m/s of face-normal volumetric velocity on the target
Cartesian grid. Their shapes are `(nz, ny, nx+1)`, `(nz, ny+1, nx)`, and
`(nz+1, ny, nx)`. The axes point toward increasing local x, y, and z. Convert
volumetric flows in m³/s by dividing by face area. Refer to
`research/bam-screening/cross_winds.py` for an OpenFOAM Cartesian example that
checks the mesh and matches signed face fluxes directly. General meshed CFD
output requires a conservative remapper before it can use this API.

The optional mixing tuple contains three scalar or cell-based diffusivities
in m²/s. The study imports RANS viscosity as `D = D_m + nut / Sc_t` for a
specified turbulent Schmidt number. Record the CFD model, boundary conditions,
grid, convergence statistics, and mixing assumption with the wind files. A
cache represents a stationary Cartesian mesh with full fluid cells. For
changing weather, cut-cell geometries, or off-grid wind conditions, use a
compatible explicitly solved flow.

## Prioritize cases by local exposure

Use `exposure_summary` and `screen_exposures` from
`swiftflow_dispersion.exposure_screen`. Supply matching time bounds,
per-window cloud volumes, and concentrations at the same receptors for each
modeled wind or closure member. A modeled 4 vol% exceedance, undefined
concentration, or an ensemble disagreement sends the case to review. The
remaining cases are ordered by maximum cloud volume. The budget can grow
when the review cases themselves exceed it.

Duration counts the lengths of output windows whose average concentration
exceeds the threshold at one or more relevant receptors. Output cadence
limits resolution. Use the per-receptor traces for equipment-specific arrival,
peak concentration, and duration. The resulting list supports simulation
prioritization and requires measurements or independently verified flow and
transport before it can support operating thresholds.

## Reuse rates in a passive isothermal screen

For an identical fixed wind, diffusivity, release position, and release
history shape, a linear scalar solver can compute a unit-rate template once
and scale the concentration by release rate. Re-evaluate threshold exceedance
and cloud volume on the scaled concentration. These threshold measures do
not scale linearly. The BAM benchmark uses distinct templates for different
release durations and positions. Keep cold source phase change, heating, and
buoyant transport in the full calculation when their states depend on the
release rate.
