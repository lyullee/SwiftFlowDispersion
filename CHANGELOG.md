# Release notes

## Unreleased — two-level facility transport

- Select a 2:1 refined cut mesh from the existing CLI and Python scenario runner.
  Use a prescribed vapor history and wind changes within a single simulation.
- Reuse the most recent compatible projected winds and geometry per batch worker.
- Track cloud reach, volume, boundary contact and cumulative hydrogen transfer
  at designated passages. Keep instantaneous diagnostics even in latest mode.
- Support opt-in compiled transport with multiple threads inside one case.
  Preserve donor order and conservative coarse–fine exchange.
- Prevent duplicate final frames when the output interval rounds to the stop time.

[Run a synthetic case](docs/REFINED_TRANSPORT.md) · [Numerical checks](docs/BOX056_RESULTS.md)

## 0.1.0a5

- Adds optional stationary face-wind caches to the single-case CLI, batch manifests, and Python API.
- Adds facility exposure screening with receptor peaks, duration above the threshold, cloud volume, and ensemble disagreement.
- Publishes BAM timing for 360 equal-input isothermal cases, a 24-case wind and mixing comparison, and cold-release results from BAM Trial 5 and FFI 1 and 3.

[Wind reuse guide](docs/FACILITY_WIND_REUSE.md) | [Reproducible benchmark and figures](research/bam-screening/facility-reuse)

## 0.1.0a4

This GitHub prerelease fixes the source revision used in the BAM outdoor facility screening pilot. The separately published 0.1.0a3 distribution and archive remain available from PyPI and Zenodo.

- Adds research options for cryogenic source and jet handoff, droplets, pool evolution, and plume feedback. See the model and file guide for supported combinations.
- Adds structured inputs for ensemble runs and optional geometry support, including cut-cell research components.
- Adds field-exchange diagnostics and maintains the documented array and manifest conventions.
- Includes the simplified BAM facility geometry, scenario definitions, 24 matched isothermal transport comparisons, the 96-case cold-vapor survey, 3D figures, and reproduction scripts.
- The BAM pilot supports the study of CFD case prioritization. It leaves coupled cryogenic CFD, the field applicability of local warning thresholds, and safety distances as further validation topics.

[BAM study results](research/bam-screening/README.md) · [Validation scope](docs/VALIDATION.md)
