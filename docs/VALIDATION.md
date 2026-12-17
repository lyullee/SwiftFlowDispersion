# Validation and scope

The previously published baseline was compared with publicly documented liquid hydrogen releases. The observations used in the comparisons remain with their publishers. These benchmark summaries are provided to characterize the research model.

| Comparison | Observations or cases | Result |
| --- | ---: | --- |
| FFI liquid hydrogen field releases | 7 tests, 210 matched concentration samples | Concentration RMSE 1.268 vol% points, 7 of 9 threshold detections and zero false positives at 4 vol%. The legacy PlumeSwift reference reported 1.462 vol% points, 6 of 9 and one false positive on the same sample set. |
| PRESLHY Trial 10 with optional thermal observation replay | Valid near-field samples | Concentration RMSE 15.63 vol% points with thermal observation replay, compared with 18.88 for the legacy reference. False positives remained higher (306 compared with 221). This analysis used thermal sensor observations as additional inputs. |
| Synthetic obstacle runtime benchmark | 6 layouts and 3D result output | With compilation caches prepared, the optimized engine completed the batch in 50.02 s with one process and 23.97 s with five. The legacy reference took 136.17 s and 39.61 s on the same workstation. These are measured batch times for the benchmark layouts. |

Sources for the experiments include the [FFI release report](https://www.ffi.no/en/publications-archive/large-scale-leakage-of-liquid-hydrogen-lh2-tests-related-to-bunkering-and-maritime-use-of-liquid-hydrogen) and the [PRESLHY D3.6 rainout report](https://hysafe.info/wp-content/uploads/sites/3/2020/08/PRESLHY_D3.6_Summary_of_Rainout_Experiments_V1.20.pdf).

The repository's six demonstration input files and media are synthetic. Their terrain, release geometry and reference wind are fixed except for the obstacle layouts. The [case metrics](../examples/obstacles/case-metrics.json) report each peak computed exceedance volume. Simulated volumes for synthetic cases do not provide a measured accuracy reference. Operational risk decisions require checking the model against representative release conditions, structures and instrumentation.

## Facility screening pilot in v0.1.0a4

The [BAM screening study](../research/bam-screening/README.md) compares a fixed SwiftFlow snapshot with a matched isothermal RANS-reference transport model, along with a separate cryogenic-vapor sweep. It documents scenario recall, a nominal virtual-probe miss, the influence of reusing wind fields on cost, and the assumptions behind the simplified facility model.
