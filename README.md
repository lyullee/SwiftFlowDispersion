# SwiftFlow Dispersion

**Fast 3D gas dispersion modeling around buildings, barriers, and industrial equipment**

SwiftFlow Dispersion calculates time-resolved hydrogen concentration on a Cartesian grid. The Python engine combines obstacle-aware diagnostic winds, conservative finite-volume transport, and optional cryogenic source physics. It can report concentrations at receptors or export a gridded field for a digital twin. The current research alpha focuses on hydrogen and liquid hydrogen (LH₂) scenarios. The first source archive used the name GasDispersion3D. See the [original version](https://doi.org/10.5281/zenodo.25074365) for historical citations.

[GitHub research alpha v0.1.0a4](https://github.com/lyullee/SwiftFlowDispersion/releases/tag/v0.1.0a4) · [PyPI v0.1.0a4](https://pypi.org/project/swiftflow-dispersion/0.1.0a4/) · [Zenodo v0.1.0a4](https://doi.org/10.5281/zenodo.25386937) · [Examples](examples/obstacles) · [Model and file guide](docs/USER_GUIDE.md) · [Validation and scope](docs/VALIDATION.md) · [Issue tracker](https://github.com/lyullee/SwiftFlowDispersion/issues)

[![Animated comparison of six synthetic LH₂ dispersion scenarios](docs/media/dispersion-preview.gif)](docs/media/overview.mp4)

[Full-resolution comparison video](docs/media/overview.mp4) · [Low-side video](docs/media/overview-side.mp4) · [Still image](docs/media/overview.png) · [Low-side still image](docs/media/overview-side.png)

Each panel shows a different synthetic layout under the same release and wind. Read the colored surfaces as hydrogen concentration levels. The red surface is the 4 vol% contour. The volume displayed on each panel counts grid cells whose one-second mean concentration meets or exceeds that level.

- [Facility screening study](#facility-screening-study)
- [Install and check the command](#install-and-check-the-command)
- [Run the synthetic LH₂ example](#run-the-synthetic-lh2-example)
- [Reproduce the six 3D examples](#reproduce-the-six-3d-examples)
- [Run your own case](#run-your-own-case)
- [Read the outputs](#read-the-outputs)
- [Use the Python API](#use-the-python-api)
- [Validation and model scope](#validation-and-model-scope)
- [License and citation](#license-and-citation)

## Facility screening study

The v0.1.0a4 research alpha archives the Python engine used for the BAM outdoor two-building screening study. The study used 96 SwiftFlow cold-vapor cases and 24 matched-input passive transport cases with an OpenFOAM RANS reference. Keeping only the upper third retained 6 of 8 reference-priority cases and missed the sole nominal virtual-probe exceedance. Keeping the upper two thirds retained all 8 and that exceedance. All six reference wind solutions were still required by that policy. The matched reference comparison concerns isothermal gas transport.

For citations, use the version-specific DOI for the software release you used. [v0.1.0a4 archive](https://doi.org/10.5281/zenodo.25386937) · [v0.1.0a3 archive](https://doi.org/10.5281/zenodo.25074645) · [All Zenodo versions](https://doi.org/10.5281/zenodo.25074364)

[Study methods and case outputs](research/bam-screening/README.md) · [24-case comparison](research/bam-screening/scenario_comparison.csv) · [3D snapshot](research/bam-screening/bam_3d_matched_window.png) · [Interactive 3D viewer download](https://github.com/lyullee/SwiftFlowDispersion/releases/download/v0.1.0a4/bam_3d_interactive.html)

To install the GitHub research alpha from its source tag, use:

    python -m pip install "swiftflow-dispersion[cryogenic,fast,geometry] @ git+https://github.com/lyullee/SwiftFlowDispersion.git@v0.1.0a4"

## Install and check the command

Create a virtual environment with Python 3.11 or later.

~~~shell
python -m venv .venv
~~~

**Windows PowerShell**

~~~powershell
.\.venv\Scripts\Activate.ps1
~~~

**macOS or Linux**

~~~bash
source .venv/bin/activate
~~~

Install the published v0.1.0a4 distribution and its example dependencies from PyPI. The smoke case runs without an input file and writes a passive scalar test field.

~~~shell
python -m pip install "swiftflow-dispersion[cryogenic,fast,visual]==0.1.0a4"
swiftflow-dispersion --help
swiftflow-dispersion smoke.npz
~~~

| Extra | What it enables |
| --- | --- |
| `cryogenic` | CoolProp properties for cryogenic feed and pool cases |
| `fast` | Numba kernels for compiled transport, equilibrium and related paths |
| `geometry` | Shapely for optional cut-cell geometry |
| `visual` | PyVista, Pillow and FFmpeg support for the example renderer |
| `test` | Pytest for local development |

The first compiled run can spend time building Numba kernels. If the command is unavailable in your shell, use `python -m swiftflow_dispersion` with the same Python environment.

## Run the synthetic LH₂ example

The installed package can export editable input files without a Git checkout.

~~~shell
swiftflow-dispersion-demo demo-inputs --inputs-only
swiftflow-dispersion lh2-field.npz --case demo-inputs/examples/synthetic_hydrogen.json --exchange-dir lh2-exchange --profile
~~~

The [example input](examples/synthetic_hydrogen.json) places a rectangular obstacle downwind of an LH₂ source. It runs for 14 simulated seconds with one-second field outputs. The optional exchange directory provides a manifest and binary arrays for an independent consumer. The [reference reader](examples/read_dt_exchange.py) can check the exchange files. Use new destinations for each run.

## Reproduce the six 3D examples

With the PyPI extras installed, run the bundled obstacle examples and render two camera views.

~~~shell
swiftflow-dispersion-demo demo-output --workers 5 --side-video
~~~

Open `demo-output/media/overview.mp4` or `demo-output/media/overview-side.mp4`. The same folder contains PNG previews and per-case clips. `demo-output/fields/` contains the NPZ fields, and `demo-output/examples/` contains the editable scenario inputs. Omit `--side-video` to render the perspective view only. PyVista requires a compatible off-screen VTK runtime.

The batch runs a single barrier, offset double barriers, a standalone building, a service corridor, a three-sided yard, and staggered equipment blocks. All six examples use a 64 × 48 × 36 grid, cells of 1 × 1 × 0.75 m, a 4 m/s westerly reference wind at 10 m, and a 0.35 kg/s downward release lasting 16 s. Each example simulates 30 s. The renderer plays those 30 s in about ten seconds. PyVista uses an off-screen VTK backend and requires a compatible graphics runtime.

`--workers 5` runs up to five independent cases concurrently. Set it to one to run cases sequentially. Both views use the same computed fields. For development, clone the repository and run `python -m pip install -e ".[cryogenic,fast,visual,test]"`.

Version 0.1.0a4 was verified from the public PyPI wheel in a clean Windows x64 environment with Python 3.12. The basic LH₂ example produced 14 one-second fields and a peak volume of 34.5 m³ at or above 4 vol%. The six obstacle cases reproduced the bundled reference peak volumes and generated 14 playable MP4s and 14 PNGs. [Reference peak volumes](examples/obstacles/case-metrics.json) · [Publishing run](https://github.com/lyullee/SwiftFlowDispersion/actions/runs/50311406974)

## Run your own case

Copy [the small example](examples/synthetic_hydrogen.json) and edit the JSON. Grid indices in code are zero-based. Physical positions are in metres from the local grid origin.

| Input fields | Meaning |
| --- | --- |
| `cells`, `spacing_m` | Count and cell size in x, y, z order |
| `boxes` | Rectangular obstacles as `[x_min, y_min, x_width, y_width, height]` |
| `wind` | Reference speed, meteorological direction the wind comes from, reference height, roughness and optional periods or wake settings |
| `ambient` | Pressure in Pa, temperature in K, and optional relative humidity as a fraction |
| `source` | Release position, time edges, one mass flow per interval, and the cryogenic or prescribed-vapor settings |
| `pool`, `plume_coupling` | Pool geometry and heat transfer, and optional plume heat, buoyancy and momentum feedback |
| `duration_s`, `output_interval_s`, `max_step_s` | Run span, reported averaging window, and internal time step ceiling |
| `receptors` | Named sample boxes and optional point probes and sensor response |
| `output_mode` | `field` for gridded output or `receptors` for compact receptor output |

Keep the source and receptor supports in the fluid domain. See the [model and file guide](docs/USER_GUIDE.md) for the source conventions, time axis, and result units.

~~~shell
swiftflow-dispersion custom-field.npz --case custom-case.json --profile
~~~

## Read the outputs

| Output | Contents |
| --- | --- |
| `h2_volpct_from_mean` in a field NPZ | Hydrogen concentration diagnosed from mean transported state, in vol%, in time, z, y, x order |
| `time_bounds_s` | Start and end of each averaging window |
| `x`, `y`, `z`, `solid` | Cell-center coordinates and solid mask |
| `volume_above_4volpct_m3` | Volume of cells at or above 4 vol% per window |
| `summary.json` in a batch case folder | Release accounting, diagnostics and optional phase timings |
| Exchange directory | Manifest, binary arrays and diagnostics for an independent reader |

The figures use spatial interpolation between cell centers and display interpolation between adjacent saved frames. Read exceedance volumes from the computed grid and use the output window when comparing detection times with observations.

## Use the Python API

~~~python
import json
from pathlib import Path

from swiftflow_dispersion.scenario import run_hydrogen_case

case_path = Path("demo-inputs/examples/synthetic_hydrogen.json")
case = json.loads(case_path.read_text(encoding="utf-8"))
summary = run_hydrogen_case(case, Path("api-demo.npz"), profile=True)
print(summary["peak_volume_above_4volpct_m3"])
~~~

Use `swiftflow_dispersion.batch.run_batch` for independent cases and `swiftflow_dispersion.exchange.export_diagnostic` for digital-twin files.

## Validation and model scope

The [validation notes](docs/VALIDATION.md) summarize results for public LH₂ reference experiments, synthetic geometry checks, and current limits. The demonstration figures use synthetic inputs. The separate BAM research figures use a simplified layout derived from a published plan. Applications involving live alarms require validation against the intended site, operating conditions, and sensor response.

## License and citation

SwiftFlow Dispersion is distributed under the [MIT License](LICENSE). Cite the revision used in your calculations with [CITATION.cff](CITATION.cff). [PlumeSwift](https://github.com/lyullee/plumeswift) and [QES](https://github.com/UtahEFD/QES-Public) are separate historical or comparison projects with their own licenses.
