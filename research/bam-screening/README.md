# BAM outdoor facility screening

This research pilot uses the two-building layout of BAM Drachhausen Trial 5, reconstructed from a [published plan](https://h2tools.org/sites/default/files/2019-08/Validation%20of%20CFD%20Modelling%20of%20LH2%20Spread%20and%20Evaporation%20Against%20Large-Scale%20Spill%20Experiments.pdf#page=5). The simplified buildings, source cells, and virtual probes are specified in [facility_geometry.json](facility_geometry.json) and [facility.obj](facility.obj). The public files contain modeled results and input assumptions. The original observations remain with their publishers.

## What was evaluated

The study used 96 SwiftFlow scenarios with prescribed cold hydrogen vapor. A 24-case subset was run with identical isothermal gas supply on both modeling chains to isolate the transport ranking. The reference chain used k–epsilon RANS wind and face fluxes from OpenFOAM 1912, with independently integrated transient passive scalar transport. The 96-case sweep includes buoyancy in SwiftFlow. Its coupled cryogenic CFD comparison is an extension of this study.

| Candidate selection from SwiftFlow | Matched reference cases run | Reference top 8 retained | Reference probe-positive cases retained | Task-based time estimate |
| --- | ---: | ---: | ---: | ---: |
| Evaluate all reference cases | 24 | 8/8 | 1/1 | 286.14 s |
| Keep the top third | 8 | 6/8 | 0/1 | 235.76 s |
| Keep the upper two thirds | 16 | 8/8 | 1/1 | 305.83 s |

The time estimate combines measured wind job times, serial scalar evaluation time, and SwiftFlow screening time where applicable. The upper-two-thirds policy still required all six reference winds. At the only nominally positive virtual probe, the peak was 4.03 vol% with a turbulent Schmidt number of 0.7, 4.58 vol% at 0.5, and 3.36 vol% at 1.0. This makes the threshold diagnosis sensitive to the scalar closure in the pilot.

[24-case comparison](scenario_comparison.csv) · [Study metrics](paper_metrics.json) · [96 cold-vapor cases](cold96_results.json) · [Ranking figure](figure_facility_ranking.pdf) · [3D figure](bam_3d_matched_window.pdf) · [Interactive 3D viewer download](https://github.com/lyullee/SwiftFlowDispersion/releases/download/v0.1.0a4/bam_3d_interactive.html)

Seven isothermal output samples in a source cell were undefined in one SwiftFlow run. Treating these samples as either below or above 4 vol% leaves the case maximum cloud volume at 300 m³ and preserves ranking. The 96 cold-vapor scenarios had finite gas concentration in open cells.

## Reproduce

The [study-source manifest](study-source.json) lists the engine source SHA-256 values. Local replay writes to a separate directory called replay by default. Set SWIFTFLOW_BAM_OUTPUT_DIR to specify its location. Check the distributed summary and source snapshot from this directory with:

~~~shell
python verify_study.py
~~~

Install the engine with the cryogenic and compiled extras and add Matplotlib and Plotly for plotting. Start an OpenFOAM 1912 container called swiftflow-bam-foam. The published runs used package version 1912.200626-1 on Ubuntu 22.04. If a container with that name is absent, one way to install the solver is:

~~~shell
docker run -d --name swiftflow-bam-foam ubuntu:22.04 bash -lc 'apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends openfoam && touch /foam-ready && exec sleep infinity'
docker exec swiftflow-bam-foam test -f /foam-ready
~~~

Use one BLAS and one Numba thread per worker to mirror the reference screening setup. Run the simulation and analysis scripts from this directory:

~~~shell
python screen.py --workers 4
python foam.py
python foam_transport.py
python foam_transport.py --sensitivity
python foam_transport.py --policy full
python foam_transport.py --policy upper
python foam_transport.py --policy upper_boundary
python cold.py
python cold96.py
python paper.py
python render_3d.py
~~~

The 640-iteration check starts with the converged 320-iteration state for the 15° and 0.5 m/s case. Copy the OpenFOAM case to logwind_15_5_i640 in the container, resume simpleFoam with startFrom latestTime and endTime 640, and export cell centers at time 640 using postProcess -func writeCellCentres -time 640. Then run check_iterations.py and verify_study.py. Published results use the fixed schedule and reporting windows listed in cases.json.
