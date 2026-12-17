# Downward cryogenic releases and spreading pool

## Finite thermal storage in a fixed spill plate

For a known thin plate or tray, use a fixed `pool.area_m2` with
`pool.heat_transfer_model: stable_film` and
`pool.plate_areal_heat_capacity_j_m2_k`. Obtain the areal heat capacity
from the plate thickness and volumetric heat capacity over the relevant
temperature range. Optionally supply `pool.plate_back_coefficient_w_m2_k`
for heat exchange with a backing at the configured initial substrate
temperature. The default backing coefficient is zero.

The plate is represented by one temperature. Each step restores heat
from the backing and then transfers heat through the film while liquid is
available. Active evaporation draws energy from the plate, so an isolated
plate cannot evaporate more hydrogen than its sensible heat and the
specified rain heat can supply. This option uses a fixed wetted footprint
and a film coefficient evaluated at the initial wall temperature.
The existing semi-infinite substrate model remains the default.

The model can account separately for vapor formed in the integral jet,
vapor formed by droplets after handoff, liquid arriving inside a ground
collection area, pool inventory, and vapor formed at the pool. The default
fixed-area path is available for existing cases.

## Case settings

Use `source.jet.post_handoff_spray` to track residual droplets after a
time-dependent evaporating jet. Set `post_handoff_spray_collect_ground`
to deliver the unevaporated fraction at its calculated ground arrival
time. The liquid must land inside a circle centered on `pool.vapor_xyz_m`
with area `pool.area_m2`. The existing `capture_fraction` applies to
liquid landing there. Wall interception and liquid landing outside the
circle remain in the unresolved liquid budget. The release uses a
specified representative diameter. Ground landing and droplet evaporation
share one continuous trajectory, so one mass can contribute to both
pathways without counting it twice.

For an experimental vertical placement check, set
`source.jet.post_handoff_spray_deposition` to `"vertical_linear"`.
A droplet's vapor and associated cooling are deposited between the two
vertical cell centers bracketing its evaporation centroid in each original
cell. The original release time, horizontal cell, evaporation amount and
ground collection are preserved. The containing cell receives the full
contribution at a solid or domain boundary. The default `"cell"` deposits
each contribution in the cell where it evaporated.

For an independent along-grid check, choose `"x_linear"`. This uses the
same rule along the grid's x axis, keeping y and elevation fixed. It
represents streamwise placement only when the case coordinates are aligned
with the release. The configuration accepts one deposition direction at
a time.

Set `source.jet.post_handoff_spray_air_temperature` to `"entraining"`
to diagnose the effect of a warming carrier. The model starts from the
handoff temperature and thermal radius, and uses the existing jet
entrainment coefficient to dilute the cold carrier. It estimates the
carrier velocity relative to the wind and evaluates the temperature
along each droplet's path. The existing heating and drag correlations
consume that local film temperature. This option uses a prescribed
carrier approximation. The grid's resolved temperature and the droplet
cloud's feedback on the carrier are outside this approximation. The
existing `"ambient"` and `"handoff"` constant-temperature options remain
available.

The optional pool configuration below uses the material's conductivity
and diffusivity to compute thermal effusivity. Existing cases can supply
`effusivity` directly. `area_m2` remains the containment limit and
`minimum_depth_m` represents the minimum effective film thickness.

```json
{
  "heat_transfer_model": "stable_film",
  "substrate": {"conductivity_w_m_k": 1.4, "diffusivity_m2_s": 6.9e-7},
  "spreading": {"minimum_depth_m": 0.005, "front_froude": 1.0, "max_step_s": 0.25}
}
```

The front follows a circular gravity-current closure with speed proportional
to the square root of film depth. The liquid balance limits wet area and
evaporation. Each wet annulus uses its own contact age to evaluate the
time-integrated substrate heat flux. On retreat the outer annuli dry;
rewetting starts a new exposure clock. `pool_spreading` in the run summary
reports time, effective radius, liquid inventory and vapor rate. The
chosen grid support continues to control where the pool vapor enters the
3D domain. Ground liquid can arrive after the simulated horizon and is
reported separately from the material that has already reached the pool.

## Component comparisons

- In the Sandia concrete test at 12.5 L/min, the published figure shows
  a pool radius on the order of 0.40 m. Using the reported concrete
  conductivity and diffusivity and an assumed 5 mm effective depth, the
  model gave mean radius 0.406, 0.428, 0.439 and 0.445 m at maximum pool
  steps of 1, 0.5, 0.25 and 0.125 s. A 0.125 s step gave a modeled mean
  vapor flow of 14.67 g/s in the 900–1,300 s period, close to the liquid
  feed of 14.76 g/s. That comparison shows the modeled steady mass balance.
  The radius reference is from a published thermocouple-derived figure.
  [Hecht, Hydrogen Safety, 2026](https://reference-global.com/article/10.58895/hysafe.70?tab=article)
- In PRESLHY Concrete02 the published four weigh-scale evaporation rates
  were 15.91, 15.73, 10.95 and 9.58 g/s. With the report's 0.25 m² pool,
  material properties and contact clock, the conduction calculation gave
  23.33, 17.02, 14.58 and 12.13 g/s. Applying an estimated finite film
  resistance gave 16.31, 13.40, 12.02 and 10.48 g/s. The mean absolute
  relative error decreased from 28.6% to 9.1% in these four windows. The
  report identifies nucleate boiling for much of this test, so the result
  measures the usefulness of the effective resistance under these
  conditions. [PRESLHY D3.3, Table 10](https://hysafe.info/wp-content/uploads/sites/3/2021/08/20210802-PRESLHY_D3_3_ReleaseMixingExperiments_V1p0.pdf#page=37)

## Outdoor downward transfer

Trials 8 and 13 use the archived full-capture comparison as their common
baseline. All reported RMSE scores below are for the full common valid
sensor record. The 4 vol% counts are sensor-seconds. A 1 mm droplet inlet
diameter, the wind, source, sensor response and existing grid support were
held fixed. [PRESLHY E3.5 dataset](https://radar.kit.edu/radar/en/dataset/nWczysTWjmuzgFKm)

| Trial | Pool option | Near RMSE (vol% points) | Near TP / FP | Far RMSE (vol% points) | Far FP |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 | Fixed, conduction | 12.571 | 1378 / 4141 | 0.806 | 24 |
| 8 | Growing, conduction | 12.134 | 1328 / 3966 | 0.817 | 38 |
| 8 | Fixed, finite film resistance | 12.224 | 1380 / 4209 | 0.776 | 0 |
| 8 | Growing, finite film resistance | 11.993 | 1405 / 4148 | 0.825 | 38 |
| 13 | Fixed, conduction | 20.050 | 3351 / 1670 | 1.930 | 478 |
| 13 | Growing, conduction | 20.017 | 3357 / 1669 | 1.930 | 478 |
| 13 | Fixed, finite film resistance | 19.777 | 3380 / 1682 | 1.913 | 487 |
| 13 | Growing, finite film resistance | 19.596 | 3377 / 1667 | 1.917 | 468 |

For these two nozzle orientations the modeled jet reaches the ground at
handoff. Tracking residual liquid from that point reproduced the pool
mass supplied by direct impact collection, 28.177 kg in Trial 8 and
38.458 kg in Trial 13. A separate short, downward-trajectory regression
case exercised airborne evaporation and subsequent ground capture in the
same release. The field tests qualify near-instantaneous ground arrival;
the partition of airborne spray needs a release with measured flight or
deposition.

Measured extents 0.85 and 1.20 m were used as containment limits in the
transfer runs. The growing pool with finite resistance reached 0.850 and
1.137 m respectively. The Sandia comparison above used a separate
containment limit and tested the extent independently. A new default is
premature because the decrease in near concentration error accompanied
additional far false positives in Trial 8.

## Directional gas handoff after ground impact

For a time-dependent jet, `source.jet.ground_impact_sectors=true` enables
an experimental gas-only handoff. It distributes the pre-existing gas
mass and cold enthalpy over 32 azimuths at impact. The initial horizontal
momentum biases the directional shares. Each radial wall jet weakens
with distance. Its deposition point includes displacement by the
ambient crossflow over the estimated radial travel time. A clearance
bound keeps the support within the domain and away from the nearest
obstacle. In calm or obstructed conditions the original compact footprint
is used. The current transfer starts on the lowest fluid layer.

`ground_impact_sector_transit=true` adds the mass-weighted mean sector
travel time to the gas arrival history. Gas still in transit at the end
of a run remains in the mass budget. The model uses one common transit
delay per source interval. Liquid capture, liquid arrival time, pool
heat transfer and pool evaporation follow their original paths. These
options require a dynamic ground-impinging jet and use the existing
gas-to-grid deposition method. Use either the sector option or
`ground_impact_spreading` for a given case.

This first-order model transfers gas mass and sensible cold enthalpy
at sector endpoints. It does not resolve post-impact droplet breakup,
additional gas–air entrainment or the wall jet velocity field on the
transport grid. Leave the sector options unset for the default model.
