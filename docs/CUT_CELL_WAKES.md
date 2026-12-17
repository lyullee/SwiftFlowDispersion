# Cut-cell geometry and obstacle wakes

`rasterize_prisms` clips vertical polygonal solids against a Cartesian
grid. The inputs are `footprint_xy_m`, `z_bounds_m`, and optional
`holes_xy_m` for each prism. Axis-aligned boxes use the existing
`[x0, y0, length, width, height]` convention. Overlapping solids are
unioned before evaluating volumes and openings. Install the optional
`geometry` extra to use these functions.

`build_cut_network` separates cell pieces when a wall or plate divides one
grid cell into disconnected fluid regions. Each piece receives its own
volume and shares a link only across a geometrically open connection.
`project_cut_flow` enforces continuity over this network, and
`run_cut_tracer` and `steady_cut_tracer` transport mass through
the same links. `node_at` samples a particular fluid piece; use it for
source and receptor locations adjacent to thin partitions. `cell_means`
provides a volume-weighted Cartesian visualization. A shared-cell average
across two sides of a partition has no physical meaning as a point reading.

`seed_prism_wakes` returns a separated mean-flow seed and a separate
roof-level vertical diffusivity increment. The cut-cell model supports passive transport and experimental cryogenic
transport through its Python APIs. The standard hydrogen scenario uses the
Cartesian buoyancy and cryogenic jet solver.

`run_cut_plume` supports an experimental `transport_flux="exponential"`
option for the shared carrier flux of hydrogen mass, cold enthalpy and
vertical momentum. Its default is `"upwind"`. Keep the upwind setting for
the validated production configuration. In the first 125 s of BAM Trial 5,
the experimental option increased RMSE from 2.739 to 3.240 vol% points and
increased the number of 4 vol% false-positive receptor windows from 27 to 31
out of 84 common receptor windows.

For steady passive tracers, `steady_cut_tracer(..., transport_flux="exponential")`
uses the same face fitting. Custom `face_conductance` supplies the original
diffusive exchange before fitting. The default is `"upwind"`. In the MUST
container array the exponential option lowered RMSE on the 40 field probes
with row-direction resistance and increased it with the plain wake field.
The 2 m row-resistance case lost one detection at 0.04 ppm while removing one
false positive. Treat this as a wind-dependent comparison option.

## Validation

**Closed partitions.** A 0.02 m vertical barrier inside 1 m cells keeps
advection and diffusion on each side separate. The transported tracer on
the opposite side is exactly zero in transient and steady checks. A plate
inside a single cell also separates the regions above and below. Split
pieces retain their measured geometric volume and the transient solver
uses the corresponding explicit step bound.

**CEDVAL A1-1.** The public GRS-734 report gives 16 approximate streamwise
comparison values from its four downstream profiles in Fig. 2.14 for
z = 0.05–0.20 m. Approximate plot read-off precision is 0.3 m/s. With the
same 2 cm grid and prism wake in both cases, streamwise RMSE was 1.43 m/s
for staircase geometry and 1.42 m/s for cut geometry. Both detected two
of the three digitized reverse-flow points. Using cut geometry without an
explicit separated wake gave 2.12 m/s RMSE and no reverse-flow detections.
The model predicted near-ground reverse flow to 0.255 m behind the building,
compared with the report's approximate 0.20–0.25 m wake extent.
[GRS-734, Figs. 2.7 and 2.14](https://www.grs.de/sites/default/files/2024-02/GRS-734_red.pdf#page=41)

**MUST wind tunnel, −45° case.** The COST 732 workbook supplied 120
footprints, 1,213 common horizontal wind samples, 496 common vertical
profile samples and 260 common normalized concentration samples. Footprint
centers came from the workbook's raster, with nominal container dimensions.
The reported source location confirms the rotation between worksheet and
wind-tunnel coordinate systems. The three variants used the same 3 m
horizontal and 0.85 m vertical grid, source position, and upstream wind.
[COST 732 workbook and guide](https://envs.au.dk/om-instituttet-1/faglige-omraader/luftforurening-udledninger-og-effekter/overvaagningsprogrammet/luftforureningsmodeller/baggrundsmateriale/excel-tools-cost-732)

| MUST metric | Staircase | Cut | Cut and enhanced vertical mixing |
| --- | ---: | ---: | ---: |
| Horizontal section streamwise wind RMSE in U/Uref | 0.213 | 0.195 | 0.195 |
| Vertical section streamwise wind RMSE in U/Uref | 0.155 | 0.140 | 0.140 |
| Concentration RMSE in C* | 0.02213 | 0.02221 | 0.02217 |
| Plume center MAE (m) | 25.48 | 25.59 | 25.59 |
| Plume width MAE (m) | 4.07 | 4.13 | 4.12 |

**PPMLES Sample 001.** The independent comparison used 91 probes from
the public 200 s LES statistics and 541 matching points from three
selected mesh-index ranges. The source coordinates were reconstructed
from Fig. 5 and the reported 225 L/min propylene rate. The source coordinate
from the plot has an estimated precision of 0.5 m. For this sample the
time-series concentration values agree in ppmv with nearby time-averaged
field nodes, checked at 12 probes. This matters because the repository
description gives a different unit convention for that file.
[PPMLES archive](https://zenodo.org/records/11394347) · [PPMLES paper](https://doi.org/10.1016/j.dib.2025.111285) · [MUST source conditions](https://www.umr-cnrm.fr/old/IMG/pdf/nagel_etal_2022_blm.pdf#page=8)

| PPMLES metric | Staircase | Cut | Cut and enhanced vertical mixing |
| --- | ---: | ---: | ---: |
| Probe wind vector RMSE (m/s) | 1.433 | 1.378 | 1.378 |
| Probe concentration RMSE (ppmv) | 1.436 | 1.623 | 1.601 |
| Four-transect plume center MAE (m) | 25.62 | 28.91 | 29.03 |
| Four-transect plume width MAE (m) | 2.95 | 3.94 | 3.96 |
| Sparse mesh concentration RMSE (ppmv) | 1.716 | 2.012 | 1.988 |

The tested cut geometry resolves partitions, and the wake seed improves
the isolated building's reverse-flow prediction. The array cases retain
substantial lateral displacement error. The current geometry and wake
options therefore remain experimental for dispersion in large arrays.

### Long obstacle rows

The optional `channel_resistance=True` wake seed reduces the cross-row
wind where the shelter of elongated obstacles overlaps. It uses each
footprint's major edge, dimensions and roof height. Its geometric rule
and settings were identical for MUST and PPMLES. The following rows
compare the cut plus vertical-mixing setup with the same setup and the
additional resistance.

| Metric | Cut plus vertical mixing | With row resistance |
| --- | ---: | ---: |
| MUST concentration RMSE in C* | 0.02217 | 0.01910 |
| MUST plume center MAE (m) | 25.59 | 21.61 |
| MUST plume width MAE (m) | 4.12 | 2.87 |
| MUST horizontal U/Uref RMSE | 0.195 | 0.228 |
| MUST vertical U/Uref RMSE | 0.140 | 0.194 |
| PPMLES probe concentration RMSE (ppmv) | 1.601 | 1.021 |
| PPMLES plume center MAE (m) | 29.03 | 17.98 |
| PPMLES plume width MAE (m) | 3.96 | 1.07 |
| PPMLES probe wind vector RMSE (m/s) | 1.378 | 1.380 |
| PPMLES sparse mesh concentration RMSE (ppmv) | 1.988 | 1.147 |

The optional resistance improves dispersion in these two array cases.
In MUST it worsens streamwise wind error and predicts 92 reverse-flow
points, of which only two coincide with the nine observed reversals.
The option remains disabled by default.

### MUST field trial 2681829

The field benchmark uses the published source coordinates and 40 mean
concentrations read from the vector markers in the published field profiles.
The 2 m horizontal, 1 m vertical cut grid predicts a field concentration
RMSE of 0.947 ppm with the existing wake seed and 0.686 ppm with row
resistance. At the 0.04 ppm measurement threshold, true detections rise from
17 to 21 out of 25 and false detections fall from six to three. The mean
concentration RMSE of PPMLES sample 074 against the same field points is
0.426 ppm. Its meteorological inputs are the closest available in the public
ensemble to the reference field case.

Increasing the numerical source support from 9 to 72 m³ changes the row
resistance RMSE from 0.686 to 0.695 ppm. At this grid spacing, the field
comparison is more sensitive to the modeled flow between the container
rows than to the tested source support. The row resistance still leaves
17.22 m of mean absolute center displacement across four transects.
[MUST field profiles](https://eliott.lumet.me/publications/2024_lumet_phd/lumet_PhD_2024_manuscript.pdf#page=112) · [PPMLES archive](https://doi.org/10.5281/zenodo.11394347) · [Run and comparison records](../../results/cfd-parity-cycle27/REPORT.md)

### Experimental recirculation depth

`seed_prism_wakes(..., recirculation_depth_ratio=ratio)` can compress the
vertical extent of the separated roll. The ratio is in (0, 1] and defaults
to one. Rescaling the streamfunction retains the peak axial perturbation
and scales its vertical velocity consistently. The velocity deficit and
wake-mixing array retain their existing definitions. Apply the existing
cut-cell pressure projection after constructing the seed. The option is
a sensitivity for local wake structure. [Independent cylinder comparison](../../results/cfd-parity-cycle78/REPORT.md)


### Experimental tip-vortex pair

`seed_prism_wakes(..., tip_vortices=True)` enables a transverse
streamfunction for the end of a prism in direct benchmark calls. It adds
crosswind and vertical velocities and leaves the existing axial deficit
and scalar mixing unchanged. The cut-flux projection still runs after
seeding. This option is disabled by default and is available for isolated
wake experiments. Cylinder PIV shows improved strong vorticity at two
resolutions, with remaining downstream orientation errors.
[Benchmark results](../../results/cfd-parity-cycle84/REPORT.md)


The optional `horseshoe_layer_ratio` adds a separately scaled pair near
the prism base for direct wind benchmarks. The ratio is incoming
boundary-layer depth divided by obstacle height. The pair is applied
before the cut-cell flux projection. The tested cylinder showed fewer
wrong-direction strong points on the lowest measured line, with a net
increase across all measured heights. Keep this option experimental.
[Independent PIV comparison](../../results/cfd-parity-cycle91/REPORT.md)

