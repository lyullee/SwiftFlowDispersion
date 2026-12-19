# Facility wind reuse and equipment exposure

The SwiftFlow Dispersion 0.1.0a5 follow-up used the simplified BAM two-building facility and the previous RANS reference. See the [wind cache interface](../../../docs/FACILITY_WIND_REUSE.md) and [runnable LH₂ example](../../../examples/facility_wind_reuse.py).

## Isothermal transport

The benchmark crosses six OpenFOAM 1912 steady k–ε winds, two source locations, five release durations, and six rates. The 360 independent solves are compared with 60 basis solutions, one per wind, site, and duration, scaled by rate. The wind and the scalar diffusivity stay fixed for this comparison. The nominal turbulent Schmidt number is 0.7. The archived [360 rows](isothermal-360.csv) report maximum 4 vol% volume, local peak, and total time with at least one probe at or above 4 vol%.

| Warm-cache workload | Measured time |
| --- | ---: |
| 360 direct transports | 210.87 s |
| Load six wind caches and build transport operators | 0.36 s |
| Compute 60 basis transports | 37.50 s |
| Scale 360 concentration fields and derive exposure metrics | 29.42 s |
| Total for reuse route | 67.28 s |

The 3.13× ratio is from one benchmark. The direct time omits post-processing, and the reuse time includes it. The six wind solves were measured separately at 267.41 task-seconds in the original study, the sum of the individual RANS job durations. The six NPZ files total 14.74 MB. All cases agreed on threshold volume and probe duration, with a maximum numerical field difference of 9.94 × 10⁻¹⁴ vol%p. Rate scaling applies to the passive isothermal path when the wind, diffusivity, source location, and timing are fixed.

For the original 24 cases, supplying only RANS wind cut the maximum cloud-volume MAE from 102.83 to 46.50 m³. Supplying both RANS wind and explicit RANS-derived scalar diffusivity reduced this to zero on the matched grid. The probe-trace RMSE was 0.00019 vol%p against the independent scalar transport. The equipment-aware policy using two winds and RANS-derived mixing retained 8/8 nominal top cases and the sole nominal probe-positive case, compared with 6/8 and 0/1 for the baseline. The nominal cutoff has ties, with 8/10 tied-inclusive cases retained and all 7 strictly above the cutoff. The nominal probe-positive case was sensitive to the turbulent Schmidt number. Its predicted peak ranged from 3.36 to 4.58 vol% across 1.0, 0.7, and 0.5.

### Rerun the warm-cache benchmark

Use the same Python environment as the engine with NumPy and SciPy. From the repository root, download [bam-rans-winds-v0.1.0a5.zip](https://github.com/lyullee/SwiftFlowDispersion/releases/download/v0.1.0a5/bam-rans-winds-v0.1.0a5.zip). Extract it into an output directory so the six NPZ files are under its `winds/` subdirectory. Set `PYTHONPATH` to the repository's `src` directory or install the package. Set `OPENBLAS_NUM_THREADS` to 1 for comparison with the recorded run.

~~~shell
python research/bam-screening/benchmark_reuse.py --output bam-replay
~~~

[Timing JSON](reuse_summary.json) · [24-case cross comparison](screening_comparison.csv) · [Complete score summary](combined_scores.json) · [Wind checksums](wind_sha256.json)

## Cryogenic comparisons

BAM Trial 5 was reconstructed at 2 × 2 × 0.5 m spacing using the earlier modeled vapor feed. Published FLACS and measurements provide 199 paired five-second sensor windows across six sensors. For the 000° site-axis interpretation with RANS wind, adding buoyant drift changed peak cloud volume from 388 to 200 m³, measured 4 vol% detections from 6/25 to 9/25, and false positives from 15/174 to 29/174. The published FLACS reference detected 24/25. Under the 330° interpretation, both RANS variants missed all measured exceedances. The reconstructed site axis, modeled vapor schedule, and sensor locations contribute uncertainty to the comparison. [BAM experiment and FLACS comparison](https://conference.ing.unipi.it/ichs2009/images/stories/papers/115.pdf#page=5)

For downward FFI tests 1 and 3, enabling buoyant drift lowered the 15-sensor mean-concentration RMSE against observations from 0.498 to 0.127 and from 2.052 to 0.531 vol%p. Published FLACS RMSE on the same sensor sets was 0.480 and 0.644 vol%p. Public plots support mean-concentration comparison. Five-second threshold duration was evaluated as a SwiftFlow sensitivity for FFI. The passive benchmark's rate scaling excludes these cryogenic cases. [Published FFI FLACS results](https://doi.org/10.3390/app132312838)

![BAM Trial 5 at 82.5 seconds with buoyant drift off and on for two site-axis reconstructions](trial5_3d_clouds.png)

[Full-size 3D figure PDF](trial5_3d_clouds.pdf) · [Trial 5 sensor time series](trial5_cold.png) · [Wind and scalar diffusivity comparison](wind_and_mixing.png)
