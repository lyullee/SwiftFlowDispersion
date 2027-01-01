# Refined transport around obstacles

[Run a JSON case](#run-the-refined-mesh-from-json) · [Run with multiple threads](#run-transport-with-multiple-threads-inside-one-case) · [Timing and mesh checks](BOX056_RESULTS.md)

Use a fixed 2:1 block to resolve a passage or barrier without refining the entire
domain. Keep interfaces in fully open fluid cells. Check threshold volumes
and boundary contact on the intended mesh. The regular solver remains the
default for cases without a refinement block. The example is synthetic.

## Library entry points

Use a `VaporSourceBox` from `swiftflow_dispersion.source_geometry` in the location field passed to `run_cut_plume`. Its lower and upper XYZ bounds are in grid coordinates in meters. The implementation rejects source volumes intersecting solids and distributes each release history to the connected fluid volumes by exact geometric overlap. Both the mass history and its specific enthalpy use the same weights. Point sources continue to use XYZ tuples.

Construct a cut network with `rasterize_prisms` and `build_cut_network`, then use `project_cut_flow` on that network. Reuse the resulting flow for different source histories under identical geometry and wind. To compare an archived Boolean mask under the same cut solver, construct its geometry with `binary_cut_geometry`.

With the `fast` extra installed, set `compile_flux=True` on `run_cut_plume` to enable the donor-oriented cut-network exchange. The finite-volume CFL and face rates are shared with the reference implementation. Zero-valued donor states are skipped exactly. This option does not require a migration of existing inputs.

## Matched time stepping on a two-level cut mesh

Use `build_refined_cut_network` with a fixed 2:1 block whose interfaces pass through wholly open cells. Project the carrier field with `project_cut_node_flow` and pass the result to `run_subcycled_cut_plume` in `swiftflow_dispersion.subcycled_cut`. The solver advances the interior of each level at its own stability limit and applies one shared advective, diffusive and vertical transfer on each interface. The return value includes the plume, actual step counts and maximum time steps by level, the refined-block mass and cold-enthalpy residuals, and optional integrated carrier fluxes for selected fine-block faces.

This entry point supports steady or piecewise-steady carriers on one cut network, upwind exchange, and mixture-inertia buoyancy. A carrier schedule switches at the specified time and synchronizes both levels. The optional frame observer receives extensive state at each output time. Monitored passage exchanges are available cumulatively at those times. The coarse interior advances before the fine sequence. During the fine steps its interior is held and its interface cells exchange with the fine block. Step sizes align with release changes and output frames. The shared-clock cut entry point remains available for other pressure and carrier options.

## Reusable run with a wind turn and source shutoff

The example is synthetic and uses the library Python API. The two grids use
meters in XYZ order. Fine geometry is expressed relative to the fine block
origin. In a facility case, rasterize the same barriers on both levels and keep
the coarse–fine interfaces in fully open fluid cells. Coordinates passed to the
source and monitor are relative to the coarse domain origin.

~~~python
import numpy as np

from swiftflow_dispersion import (
    CartesianGrid, RefinedCloudMonitor, ReleaseHistory, prepare_refined_dispersion,
)
from swiftflow_dispersion.cryogenic import FlashState, ideal_dry_mixture
from swiftflow_dispersion.cut_geometry import rasterize_prisms
from swiftflow_dispersion.plume import PlumeCoupling
from swiftflow_dispersion.refined_cut import build_refined_cut_network

coarse = CartesianGrid((16, 12, 8), (0.5,) * 3)
fine = CartesianGrid((8, 8, 8), (0.25,) * 3)
network = build_refined_cut_network(
    coarse, rasterize_prisms(coarse), fine, rasterize_prisms(fine), (5, 4, 0),
)
prepared = prepare_refined_dispersion(
    network, [(0.0, 2.0, 270.0), (0.73, 2.0, 250.0)],
    reference_height_m=3.0, roughness_m=0.02, mixing_speed_m_s=2.0,
)

ambient_k, pressure_pa, vapor_k = 293.15, 101325.0, 80.0
vapor = FlashState(1.0, vapor_k, vapor_k, 0.0)
source_xyz = (3.0, 2.75, 0.75)

def diagnose(hydrogen_kg_m3, cold_j_m3):
    return ideal_dry_mixture(
        hydrogen_kg_m3, np.zeros_like(hydrogen_kg_m3), vapor,
        ambient_k, pressure_pa, cold_content_j_m3=cold_j_m3,
    )

for surge_kg_s in (0.02, 0.035):
    source = ReleaseHistory((0.0, 0.91, 1.21, 1.70), (0.02, surge_kg_s, 0.02))
    monitor = RefinedCloudMonitor(network, diagnose, source_xyz)
    result = prepared.run(
        [(source_xyz, source, vapor_k)], diagnose=diagnose,
        ambient_density_kg_m3=float(diagnose(np.zeros(1), np.zeros(1))[2][0]),
        ambient_temperature_k=ambient_k,
        coupling=PlumeCoupling(buoyancy_length_m=1.0, buoyancy_model="mixture_inertia"),
        duration_s=2.0, output_interval_s=0.25, max_step_s=0.2,
        frame_observer=monitor,
    )
    print(result.coarse_steps, result.fine_steps)
    print(monitor.snapshots[-1])
~~~

- Supply wind rows as start times in seconds, reference speeds in m/s, and
  meteorological wind-from bearings in the grid frame. The first row starts at
  zero. Subsequent times fall inside each run. Repeated winds share a projected
  field, and all directions on the mesh use one projection plan. The explicit
  mixing speed holds neutral diffusivity fixed across wind segments.
- Each call starts with zero plume inventory. The release segments within one
  call share a time grid. Use an independent monitor per call for per-run reports.
  A snapshot gives volume in m³ and maximum horizontal leaf-center distance
  from the supplied source in m. The boundary test uses adjoining open faces
  and excludes the ground. Values describe the sampled instants.
- A prescribed vapor temperature and emission history feed the cut solver. The
  example uses dry-gas equilibrium and mixture-inertia buoyancy. The JSON scenario runner selects this solver when the input includes a refinement block. The optional `fast` extra
  enables `compile_flux=True`.

### Performance and output sensitivity

See the [Box056 analysis](BOX056_RESULTS.md) for matched timings, boundary
contact and threshold decisions. In a separate short study, reusing one setup
for two 2 s cases reduced elapsed time from 314.88 to 195.99 s. The
time-averaged field hashes matched the fresh runs. The share of setup costs
will vary with scenario length.

## Run the refined mesh from JSON

From a repository checkout, use the example through the regular command.

~~~console
swiftflow-dispersion checkout-demo.npz --case src/swiftflow_dispersion/demo_data/refined_vapor.json --profile
~~~

The sample is also included as `demo_data/refined_vapor.json` in installed
packages. An installed package can copy it to the current directory.

~~~console
python -c "from importlib.resources import files; from pathlib import Path; Path('refined_vapor.json').write_bytes(files('swiftflow_dispersion').joinpath('demo_data', 'refined_vapor.json').read_bytes())"
swiftflow-dispersion refined.npz --case refined_vapor.json --profile
~~~

| JSON input | Meaning |
| --- | --- |
| `cells`, `spacing_m` | Coarse-grid XYZ dimensions and spacing. |
| `refinement.lower_cell_xyz`, `refinement.fine_cells` | Coarse cell indices of the refined origin and even fine-cell counts in XYZ. The fine spacing is half the coarse spacing on every axis. |
| `refinement.mixing_speed_m_s` | Reference speed for isotropic neutral diffusivity throughout the calculation. |
| `boxes` | Optional ground-level rectangular obstacles as `[x, y, length, width, height]` in meters. |
| `prisms` | Optional solids with a `footprint_xy_m` ring, `z_bounds_m`, and optional `holes_xy_m` rings. All coordinates are relative to the coarse domain origin. |
| `wind.periods` | Successive `end_s`, `speed_m_s`, `from_deg` records. They end at `duration_s`. Supply a constant wind by putting `speed_m_s` and `from_deg` in `wind`. Both forms use `reference_height_m`, `roughness_m` and optionally `grid_x_bearing_deg`. |
| `source` | `mode: prescribed_vapor`, interval edges `times_s`, `rates_kg_s`, `temperature_k_by_interval`, `minimum_temperature_k` and `vapor_xyz_m`. An optional `vapor_support` box specifies `lower_xyz_m` and `upper_xyz_m` and lies entirely on one level. |
| `refinement.passages` | Optional +x sections defined by `x_m`, `y_bounds_m`, `z_bounds_m`. Net advective and diffusive H₂ transfer is summed on the selected open fine faces. Face centers select the y/z ranges. |
| `output_mode` | `field` stores all interval-mean leaf fields. `latest` stores the last interval-mean field and retains the complete instantaneous diagnostics. |

The refined solver uses prescribed hydrogen vapor, dry-air equilibrium,
projection-only carrier winds, upwind exchange and mixture-inertia buoyancy.
Its NPZ contains `leaf_centers_m`, `leaf_spacing_m`, `leaf_volume_m3`,
`time_bounds_s` and `concentration_volpct`. Concentration is diagnosed from
the interval-mean hydrogen and cold-enthalpy fields. The separate
`snapshot_*` arrays are sampled instantaneous metrics. Passage mass in
`passage_cumulative_hydrogen_kg` is cumulative from time zero. The JSON summary
reports sampled first arrival and clearance and reports a missing clearance
when the threshold persists through the final output. With `--profile`, the
summary gives separate geometry, wind, transport and output timings.

The leaf NPZ uses different geometry arrays from the regular rectangular-grid
exchange format. Run the refined case with `--case` and optionally
`--profile`. Its JSON supplies its own piecewise-projected winds.

For several releases with the same mesh, obstacles, wind and mixing speed, use
the existing batch manifest format, for example
`[{"id":"base","input":"base.json"},{"id":"surge","input":"surge.json"}]`.

~~~console
swiftflow-dispersion-batch manifest.json results --workers 1 --profile
~~~

Each worker retains the latest compatible setup while it runs the batch. A
single worker reuses that setup across consecutive compatible entries.
Multiple workers prepare their own meshes and winds. Each summary reports
`refined_setup_reused`.

## Run transport with multiple threads inside one case

Install the fast and geometry extras. Enable both flags in the JSON input
and set the Numba thread count before starting Python. From a checkout
in PowerShell, the following commands create a new synthetic case and output:

~~~powershell
$env:NUMBA_NUM_THREADS = "5"
python -c "import json, pathlib; c=json.loads(pathlib.Path('src/swiftflow_dispersion/demo_data/refined_vapor.json').read_text(encoding='utf-8')); c.update(compile_flux=True, parallel_flux=True); open('parallel.json','x',encoding='utf-8').write(json.dumps(c))"
swiftflow-dispersion parallel.npz --case parallel.json --profile
~~~

With one available Numba thread the solver uses its serial compiled path.
With multiple threads it gathers each cell's carrier contributions in donor
order. Active vertical face transfers are independent, then each cell adds its
incoming and outgoing transfers in face order. CFL selection, the subcycle
clock and conservative exchange between refinement levels retain their
serial ordering.
