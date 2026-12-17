# Separate thermal spreading in the cryogenic jet handoff

The optional `source.jet.thermal_lewis_number` controls the near-field
radial spread of cold enthalpy released into the Eulerian grid. Set it on
a case that uses an integral jet and grid transport.

```json
"thermal_lewis_number": 0.96
```

The default of `1.0` uses the original shared injection footprint. The
screened values are effective radial turbulent Lewis numbers, defined as
thermal diffusivity divided by hydrogen mass diffusivity. With exit radius
`r0` and hydrogen handoff radius `rH`, the thermal radius is
`sqrt(min(r0, rH)**2 + Le * max(0, rH**2 - r0**2))`. This scales the added
radial variance for similar profile shapes. The spread accumulates over
the unresolved jet and is applied at the handoff; the jet centerline,
entrainment, evaporation and pre-handoff concentration probe are computed
with the existing integral model. The grid then transports hydrogen and
cold enthalpy as conservative tracers. The same grid transport settings
remain in force after handoff.

The mass and momentum distributions retain the standard footprint. The
jet solver derives the thermal radius separately, and the grid source
normalizes each footprint over its fluid cells. The existing uniform or
parabolic profile and cell or linear deposition setting apply to both.
When available, handoff metadata show each radius, the fraction excluded
by clipping, and the number of injection cells. `cold_enthalpy_emitted_j`,
`cold_enthalpy_balance_error_j` and `balance_error_kg` provide conservation
checks. Dry and moist diagnostics can evaluate cold air in cells without
hydrogen. The existing plume feedback eligibility and pre-handoff
thermocouple treatment are outside this change.

Ge et al. report a radial value near 0.96 for their 103 K gas-jet case.
The value 0.80 is a stronger radial sensitivity setting. Neither is a
calibration for flash-boiling outdoor releases. The optional field
comparison uses fixed inputs and retains the default pending validation.
[Radial and axial mixing measurements, Ge et al. 2026](https://reference-global.com/article/10.58895/hysafe.79?tab=article)

## Screening results

The laboratory comparison used 36 distinct radial stations in Table 4 of
Ge et al., excluding Test 9 from which the nominal 0.96 value was selected.
For Gaussian profiles the published mass-fraction and enthalpy coefficients
imply a relative width of `sqrt(eta_mass / eta_enthalpy)`. Relative-width
RMSE was 0.0610 for 1.0, 0.0475 for 0.96 and 0.0715 for 0.80. This comparison
tests the relative-width approximation using published fitted profiles.
[Ge et al., Tables 4–5](https://reference-global.com/article/10.58895/hysafe.79?tab=article)

### PRESLHY E3.5 Trial 10

The same measured time-varying flow shape and flash inlet history were used
in every run. The rates were normalized to a total feed of 44.55 kg over
174 s. Each case used the same observed wind, a 0.50 × 0.50 × 0.25 m grid,
a 0.035 s maximum solver step and 20 W/(m²·K) plume ground heating.
The simulation ran for 200 s. Scoring used the first 174 one-second bins
after valve opening, preserving the archived validity flags. Scoreable
concentration samples numbered 4,698 near the release and 4,658 downwind.
Temperature used the resolved grid at six approximately collocated
near-jet thermocouples and thirty downwind thermocouples. The probe
overlay for pre-handoff gas concentration was applied equally to all runs.
No thermocouple observations were assimilated. [PRESLHY E3.5 experiment](https://radar.kit.edu/radar/en/dataset/nWczysTWjmuzgFKm)

| Metric | Shared 1.0 | Separate 0.96 | Sensitivity 0.80 |
| --- | ---: | ---: | ---: |
| Near concentration RMSE (vol% points) | 17.574 | 17.402 | 17.253 |
| Near temperature RMSE (K) | 87.795 | 86.461 | 85.498 |
| Near 4 vol% true positives / false positives (sensor-seconds) | 583 / 636 | 583 / 639 | 582 / 657 |
| Near first-arrival MAE, 15 common sensors (s) | 16.4 | 11.4 | 11.5 |
| Downwind concentration RMSE (vol% points) | 1.011 | 1.023 | 1.137 |
| Downwind temperature RMSE (K) | 6.085 | 6.137 | 6.620 |
| Downwind 4 vol% true positives / false positives (sensor-seconds) | 1 / 69 | 1 / 81 | 1 / 128 |
| Downwind first-arrival absolute error, one common sensor (s) | 33 | 33 | 33 |

There were 1,818 near and four downwind positive sensor-seconds. At common
downwind sensor TC9M, the first modeled detection was 33 s early for all
three runs. TC10L first exceeded 4 vol% 57 s early with 0.96 and 63 s early
with 0.80. Its measured positive sample was missed in both runs. The
average near temperature bias was +38.7 K for 1.0 and +41.1 K for 0.96,
despite a smaller RMSE for 0.96. Direct vapor injection was 18.410805 kg
and injected cold enthalpy was 70.502103 MJ for all three variants to the
shown precision. Absolute closure residuals were below 10⁻¹² kg and
3 × 10⁻⁶ J in Trial 10.

At 0.96 the 12 additional downwind false-positive samples all occurred
after the first 25 s. The largest increases were at the 0.5 m sensors
TC9L (+7) and TC10L (+6). The pre-handoff concentration traces and jet
occupancy fractions were identical across the variants. The deterioration
appeared in the grid-resolved part of the predictions, where changing the
distribution of cold content also changes density and buoyancy feedback.

### FFI outdoor LH₂ tests

The baseline and nominal variant were each rerun for all seven cases at
the published point-receptor positions, using the original observation
windows. Each test provided 30 paired means. The rerun baseline agreed
with the archived baseline RMSE within 10⁻⁶ vol% points in every case.
[FFI outdoor tests](https://www.ffi.no/en/publications-archive/large-scale-leakage-of-liquid-hydrogen-lh2-tests-related-to-bunkering-and-maritime-use-of-liquid-hydrogen)

| Test | Shared RMSE (vol% points) | Separate 0.96 RMSE (vol% points) | 4 vol% detections, both runs |
| --- | ---: | ---: | ---: |
| 1 | 0.101786 | 0.101789 | 0 / 0 |
| 2 | 0.570731 | 0.570737 | 0 / 0 |
| 3 | 0.496225 | 0.496189 | 0 / 0 |
| 4 | 1.366554 | 1.366297 | 2 / 3 |
| 5 | 0.842145 | 0.842132 | 0 / 0 |
| 6 | 2.832056 | 2.836968 | 5 / 6 |
| 7 | 0.277562 | 0.277563 | 0 / 0 |
| Pooled | 1.268103 | 1.269628 | 7 / 9 |

Both variants produced zero false positives. A separate box-average
sensitivity check gave six detections with 0.80, compared with seven for
1.0 and 0.96 under that same box operator. Test 6 accounted for the lost
detection. The nominal split remains optional because the small near-field
gain in Trial 10 coincided with additional downwind false positives.

### Mass-matched flow, nozzle state and radial mixing

A 2 × 2 × 2 comparison used the same 44.55 kg over 174 s in every case.
The constant-rate control used 0.25603 kg/s. The variable-rate cases
used the measured time profile after mass normalization. The fixed
nozzle used a saturated-feed flash calculation and the developed median
exit speed of 8.173 m/s. The time-varying nozzle used the measured
pressure and temperature flash overrides for initial cooling and the
paired exit-speed history. Keeping each component's history while
changing the others creates numerical counterfactuals. The transient-nozzle
effect consequently combines the associated enthalpy, vapor fraction and
momentum changes. The fixed-rate and transient-nozzle combinations
serve as sensitivity controls. The observed joint nozzle and rate history
comes from Trial 10.

The table uses identical validity windows for concentration and
temperature. Arrival absolute error uses the 12 near sensors and the
one far sensor with measured and predicted exceedances in all eight
cases. The earlier table uses 15 near sensors common to its three
mixing variants.

| Rate | Nozzle | Le | Near concentration RMSE (vol% points) | Near temperature RMSE (K) | Near TP / FP | Near arrival MAE (s) | Far concentration RMSE (vol% points) | Far temperature RMSE (K) | Far TP / FP | Far arrival error (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | Fixed | 1.00 | 17.780 | 88.082 | 414 / 684 | 25.25 | 1.043 | 6.416 | 1 / 89 | 61 |
| Fixed | Fixed | 0.96 | 17.635 | 87.612 | 447 / 684 | 25.17 | 1.046 | 6.424 | 1 / 89 | 61 |
| Fixed | Time-varying | 1.00 | 18.138 | 87.597 | 529 / 821 | 29.67 | 1.109 | 6.100 | 1 / 125 | 69 |
| Fixed | Time-varying | 0.96 | 18.053 | 87.027 | 547 / 824 | 29.67 | 1.117 | 6.113 | 1 / 128 | 69 |
| Time-varying | Fixed | 1.00 | 17.626 | 87.809 | 529 / 620 | 16.42 | 1.046 | 6.108 | 1 / 77 | 33 |
| Time-varying | Fixed | 0.96 | 17.411 | 86.205 | 533 / 631 | 15.92 | 1.074 | 6.169 | 1 / 109 | 33 |
| Time-varying | Time-varying | 1.00 | 17.574 | 87.795 | 583 / 636 | 20.83 | 1.011 | 6.085 | 1 / 69 | 33 |
| Time-varying | Time-varying | 0.96 | 17.402 | 86.461 | 583 / 639 | 14.58 | 1.023 | 6.137 | 1 / 81 | 33 |

Averaged across the other two factors, the observed rate history lowered
near concentration RMSE by 0.398 vol% points, near false positives by
121.75 sensor-seconds and the common near arrival MAE by 10.50 s. The
nominal radial split lowered near concentration RMSE by 0.154 vol%
points and near temperature RMSE by 0.994 K. Its far false positives
increased in three source configurations and were equal in the fourth.
At fixed rate the transient nozzle increased near false positives by
137–140. With the observed rate shape the increase was 8–16. The near
timing effects and the large interaction support preserving the rate
history for future source validation. The shared footprint remains the
default.

## Follow-up on downstream 4 vol% false positives

The follow-up held the Trial 10 wind, 44.55 kg feed, nozzle history,
scoring operator and observation masks fixed. With cell deposition,
thermal separation at Le = 0.96 added 15 and removed three downstream
false-positive sensor-seconds. Thirteen additions were concentrated at
the 0.5 m receptors TC10L (86–91 s) and TC9L (137–143 s). In those
crossing intervals their resolved box concentrations rose by 0.70 and
0.61 vol% points and their point temperatures fell by 1.60 and 1.18 K
on average. The pre-handoff jet contribution remained identical.

The minimum grid buoyancy slip velocity changed from −0.275 to
−0.894 m/s, with unchanged integrated cold injection (70.502 MJ).
Disabling grid buoyancy collapsed the difference between the source
footprints, and both variants produced 315 downstream false positives.
Turning off ground heat kept the divergence and raised both counts to
189 and 209. These controls identify the thermal footprint's interaction
with the grid buoyancy closure as the main cause in this configuration.
The maximum slip is a domain diagnostic and does not give the velocity
at either sensor.

The handoff thermal radius shrinks by about 2%. For the archived
174 handoff states, cell deposition redistributed a median 1.56% and
up to 9.64% of a state's cold flux relative to the shared footprint.
Linear deposition reduced these values to 1.25% and 3.03%. This uses
the same linear deposition for hydrogen, enthalpy and the jet momentum
source. The narrower physical thermal footprint stays in effect.

```json
{
  "thermal_lewis_number": 0.96,
  "handoff_deposition": "linear"
}
```

Set both keys inside the existing integral `source.jet` configuration.
The paired shared-footprint run with linear deposition is a control
for the effect of changing the deposition operator itself.

| Trial 10 setting | Near concentration RMSE (vol% points) | Near temperature RMSE (K) | Near arrival MAE (s) | Near TP / FP | Downwind concentration RMSE (vol% points) | Downwind temperature RMSE (K) | Downwind TP / FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cell, shared | 17.574 | 87.795 | 18.19 | 583 / 636 | 1.011 | 6.085 | 1 / 69 |
| Cell, 0.96 | 17.402 | 86.461 | 13.50 | 583 / 639 | 1.023 | 6.137 | 1 / 81 |
| Cell, 0.98 | 17.470 | 87.088 | 14.19 | 581 / 633 | 1.015 | 6.088 | 1 / 73 |
| Linear, shared | 17.507 | 87.830 | 18.25 | 608 / 642 | 1.000 | 6.080 | 1 / 66 |
| Linear, 0.96 | 17.261 | 86.211 | 14.13 | 605 / 645 | 1.009 | 6.101 | 1 / 68 |

Arrival MAE here uses the same 16 near sensors identified by both cell
baseline runs. All five rows matched those 16 sensors. At the reference
downstream sensor TC9M the first crossing was 33 seconds early in all
five. The two original cell cases have the same record counts as the
original comparison; the earlier table's 15-sensor subset also includes
the stronger Le = 0.80 run.

Linear deposition with separated mixing reduces the extra downstream
false positives and retains the near-field error improvements. Its
largest downward slip is −0.489 m/s. The shared-footprint linear control
has fewer downstream false positives and has a higher near concentration
and temperature error than the separated linear configuration. The
near and downwind threshold metrics retain a tradeoff.

### FFI transfer of the follow-up options

All seven outdoor tests were rerun on the original point sensors and
observation windows. The archived shared and 0.96 cell-deposition
runs reproduced every output array. The total is pooled over 210 point
and window pairs.

| FFI test | Cell, shared RMSE (vol% points) | Cell, 0.96 | Cell, 0.98 | Linear, 0.96 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.10179 | 0.10179 | 0.10179 | 0.10156 |
| 2 | 0.57073 | 0.57074 | 0.57073 | 0.57092 |
| 3 | 0.49623 | 0.49619 | 0.49621 | 0.49651 |
| 4 | 1.36655 | 1.36630 | 1.36644 | 1.37140 |
| 5 | 0.84214 | 0.84213 | 0.84213 | 0.84271 |
| 6 | 2.83206 | 2.83697 | 2.83409 | 2.86122 |
| 7 | 0.27756 | 0.27756 | 0.27756 | 0.27759 |
| Pooled | 1.26810 | 1.26963 | 1.26873 | 1.27824 |
| 4 vol% TP / FP | 7 / 0 | 7 / 0 | 7 / 0 | 6 / 0 |

Linear 0.96 reduced the Test 6 prediction at OC_09 from 4.031 to
3.930 vol%, with 13.3 vol% measured. This explains the extra missed
positive and shows that both predictions underestimate this sensor.
Cell 0.98 gave 4.030 vol% at OC_09. It retained the pooled FFI
classification and cut the Trial 10 downstream false-positive increment
from twelve to four, with a smaller near-field improvement than cell
0.96. The published default remains shared, cell-based deposition.

### Matched runtime

The runtime batches used one process and one compute thread per case
and launched the three configurations together, after the accuracy
batches finished. Each run computed the identical receptor output and
wrote the local file. The rerun arrays exactly matched the scored
archives. Trial 10 used 10,717 grid steps and FFI Test 6 used 4,125
steps for each configuration.

| Scenario | Cell, shared (s) | Cell, 0.96 (s) | Linear, 0.96 (s) |
| --- | ---: | ---: | ---: |
| Trial 10 wall time | 138.05 | 129.65 | 136.68 |
| Trial 10 process CPU time | 137.55 | 129.17 | 136.05 |
| FFI Test 6 wall time | 11.95 | 12.34 | 13.46 |
| FFI Test 6 process CPU time | 11.81 | 12.22 | 13.41 |

These are individual matched measurements on the same machine. Shared
memory bandwidth and background load vary with concurrent workloads.
The archived timings for the seven-case FFI screening were collected
while other cases were running. They provide per-case elapsed times
and do not support a controlled speed comparison of the full FFI batch.

In a separate two-process batch, with one compute thread per case,
the shared footprint took 112.34 s and cell deposition at Le = 0.98
took 108.03 s. Process CPU times were 112.19 and 107.84 s. Compare
these two jobs within their own batch.

### Experimental jet probe geometry

By default, each pre-handoff probe is evaluated against individual jet
segments. Set `source.jet.join_continuous_probe_sections` to `true` to
also evaluate the shared interior section when neither adjacent segment
projects onto the probe. This applies to gas and temperature probes. The
shared-section check requires two nonzero segments with positive flight
time. The probe domain ends at handoff. The option defaults to `false`.

### Coupled droplet and air entrainment option

Set `source.jet.couple_droplet_entrainment` to `true` for a dynamic integral jet with `interfacial_drop_diameter_m` specified. The jet estimates gas–liquid slip by balancing isolated-droplet drag against the gas momentum change associated with ambient-air entrainment. The entrainment closure uses the resulting gas velocity. The evaporation rate uses Ranz–Marshall heat transfer at the local film temperature. The existing mixture enthalpy limits phase change, and flight and handoff use the mass-weighted mixture momentum. The option defaults to `false`.

The closure represents the spray with the existing characteristic diameter and a local steady relative velocity. Gas density uses the local hydrogen–air composition. Viscosity and conductivity use an air film approximation.

[Isolated-droplet heat transfer](https://doi.org/10.3390/fluids8090239) · [LH₂ non-homogeneous dispersion study](https://www.sciencedirect.com/science/article/pii/S0360319917341691)

### Experimental ground-impact footprint and vertical mixing

Set `source.jet.ground_impact_spreading` to `true` with a time-dependent
jet handoff to distribute directly released vapor and its cold enthalpy
over a wider ground footprint when the jet strikes the ground. The
radial wall-jet approximation uses incoming gas momentum, an effective
layer thickness of 0.09 times radius, and the local crossflow speed.
The footprint is limited by available clearance. The liquid feed to
the pool retains its configured treatment. The output's
`ground_impact_spread_radius_m` gives the deposition radius per impact.
This option defaults to `false` and requires a direct handoff without
ground-jet retention, a stratified section profile, or injected momentum.
[Radial wall-jet growth approximation](https://journals.sagepub.com/doi/10.1177/17568277211059073)

With `neutral_mixing: true`, set `wind.vertical_scalar_schmidt` to a
positive number to divide the existing vertical scalar diffusivity by
that number. The default corresponds to one. This applies to grid
transport of hydrogen and cold enthalpy after handoff. Horizontal
diffusivities and wind velocities retain their configured values.
A value of 0.7 is supported by tracer diffusion studies in a neutral
surface layer. [Hassid, 1983](https://doi.org/10.1016/0004-6981(83)90125-7)


### Experimental attached-jet footprint shape

Set `source.jet.handoff_ground_aspect_ratio` to a number at least one
for a time-dependent jet with `retain_ground_jet` enabled. The default
is one. An attached jet with a horizontal axis uses the square root
of the number as the wall-parallel stretch perpendicular to the jet.
By default, the vertical offsets contract by the inverse factor, so
the continuous half-ellipse has the same area as the baseline half-circle.

Set `source.jet.handoff_ground_preserve_height` to `true` to keep the
baseline vertical sample offsets. The same lateral stretch then spreads the
source over a larger area. Both settings use the existing normalized
finite-volume deposition weights and report samples rejected by solid
cells or domain boundaries. The settings change the transfer footprint
while preserving supplied hydrogen and cold enthalpy. Integral-jet flight, entrainment, evaporation and impact spreading are
calculated before the footprint adjustment. Inspect
`clipped_footprint_fraction`, `ground_footprint_stretch_xy` and
`ground_footprint_preserve_height` in each reported handoff state. Set
`audit_handoff_footprint` to `true` to report weighted source-position moments.

The FFI sensitivity used a dry-wall-jet ratio as a geometric bracket.
Calibration and adoption for liquid hydrogen require independent
near-ground measurements and acceptable far-field performance.
[Dry wall-jet velocity measurements](https://yetl.yabesh.ir/yetl1/handle/yetl/146382)

The experimental `source.jet.handoff_ground_lateral_profile: wall_layer`
option confines the stretch to the wall side of the footprint. It requires
`handoff_ground_preserve_height: true`. The stretch decays smoothly to unity
with height and reaches unity at the half-chord height of the folded
circular sampling support. `uniform` is the default lateral profile.
The option is applied only to a ground-attached, nearly horizontal jet
with a non-unit aspect ratio. The results record the active profile as
`ground_footprint_lateral_profile`. FFI 4 and 6 sensitivity runs did not
meet the full detection and false-alarm acceptance criteria.
[Wall-layer test and results](../../results/cfd-parity-cycle69/REPORT.md)


### Bulk phase at an integral-jet probe

`jet_probe_hits(..., include_vapor_mass_fraction=True)` appends the local
bulk hydrogen vapor mass fraction to each resolved hit. With temperature
or radial weights enabled, the phase is always the last tuple element.
The sample follows the same selected segment and interpolation as the
existing hit. It represents section-average hydrogen phase, so any
instrument-response model still needs its own droplet exposure closure.
[PRESLHY phase and timing comparison](../../results/cfd-parity-cycle77/REPORT.md)


### Conservative dry-gas section reconstruction

`GaussianDryJetSection` in `jet_radial.py` reconstructs a steady section
from radius, hydrogen vapor and dry-air flow rates, bulk temperature,
and ambient temperature. `flux_densities(radius_m)` returns hydrogen and
air mass flux densities (kg/(m²·s)) and signed sensible heat deficit
density (W/m²). `sample(radius_m)` gives hydrogen mole percent (vol%)
and local temperature (K). The area-integrated species and sensible
deficit match the supplied section state. The calculation uses constant
specific heats and shares a normalized shape between hydrogen and
sensible deficit. Treat it as a dry-gas diagnostic. The centerline test
against Ge et al. gave larger amplitude errors than the uniform section,
so the scenario solver retains its existing observation model.
[Independent amplitude comparison](../../results/cfd-parity-cycle82/REPORT.md)


### Entrainment heating in the integral jet

Set `source.jet.entrainment_heating: true` to include the loss of resolved
kinetic energy when ambient air joins the pressure-matched integral jet.
The heat is included in the local sensible or latent balance before the
jet is deposited. Active handoff records report `entrainment_heat_w` in
watts. The option is off by default. The high-speed dry jet tests improved,
while PRESLHY Trials 11 and 12 showed little overall benefit and greater
false detection at some near-field points.
[Dry gas validation](../../results/cfd-parity-cycle97/REPORT.md) ·
[Two-phase field validation](../../results/cfd-parity-cycle96/REPORT.md)



## Temperature-dependent sensible enthalpy in the dry integral jet

Set `source.jet.temperature_dependent_hydrogen_enthalpy: true` for a dry,
time-dependent evaporating jet. This option uses CoolProp ideal-gas heat
capacity for the source fluid (`Hydrogen` or `ParaHydrogen`). The jet integrates
it on a 15–600 K table and inverts the sensible energy left after evaporation
to obtain the section temperature. The section transfers its extensive
hydrogen mass and sensible energy to the existing grid transport.

The option is experimental and defaults to false. It is limited to the dry
bulk-section path. Moist entrainment, radial two-zone or edge profiles, and
post-handoff spray use their own thermal closures. Grid temperature inversion
uses the existing closure. The grid cold-content tracer requires nonnegative
sensible deficit at handoff. Install the `cryogenic` extra for CoolProp.


## Experimental momentum-based jet entrainment

Set `source.jet.entrainment_momentum` to `"bulk"` to scale the axial dry-jet air
intake by the square root of the bulk-to-ambient density ratio. Set it to
`"gas_bound"` to use gas mass only in that density scale and retain the
existing geometric intake as a lower bound. Both use the existing inlet,
section velocity, entrainment coefficient and wall corrections. Flash
fractions and the droplet heat-transfer equation are unchanged.

Omit the setting for the default geometric intake. These comparisons apply
to evolving dry jet calculations with axial entrainment. Moist entrainment,
arc-wind intake, projected crossflow intake and inert carried liquid use
their separate closures.


## Experimental co-moving droplet spectrum

Set `source.jet.droplet_geometric_sigma` to a value in [1, 3]. A value of 1
keeps the single-diameter model. Larger values spread the **mass-weighted**
droplet diameter distribution. With this setting, the existing
`interfacial_drop_diameter_m` is the initial Sauter mean diameter D32. The
quadrature preserves total liquid mass and total initial surface area.

Each size class uses the same accumulated d² exposure along the existing
trajectory. The total kinetic evaporation from the classes is still limited
by the section's available heat. The integral jet does not apply size-dependent trajectories or slip heat
transfer during flight. It remains separate from coupled droplet entrainment.

With `post_handoff_spray: true`, each surviving size bin continues as an
isolated droplet trajectory after jet handoff. Its starting diameter is
recovered from the heat-limited residual liquid mass. The spray report
retains the original jet-vapor mass separately and reports spray vapor,
late vapor, ground interception and unresolved liquid for each bin.
`post_handoff_spray_collect_ground` can move captured ground liquid to a
configured pool. The liquid that hits the ground is otherwise kept in the
uncaptured liquid balance. Set `post_handoff_spray_latent_feedback: true`
to include the evaporative cooling in the spray source's energy budget.
