# Box056: what changed in a 30-second hydrogen simulation

**The five-thread runs took about 29 seconds less than the single-thread runs**
for wind preparation plus transport. The two timing ranges did not overlap in
this small sample. These runs check numerical consistency and computational
cost on one site. They do not measure agreement with field sensors.

## Matched comparison

This prescribed-vapor calculation used 0.5 m cells with a fixed 0.25 m block, two wind projections,
and 0.5 s sampling. The wind turned at 7.3 s, vapor flow rose from 0.20 to
0.35 kg/s between 10.2 and 11.8 s, and the release stopped at 14.7 s.
The total prescribed release was 3.18 kg. Each run used 2,373 coarse and 7,037 fine steps. The geometry and its derived inputs
are held locally. The [public example](../src/swiftflow_dispersion/demo_data/refined_vapor.json)
exercises the same software path on a different, synthetic network.

| Threads | Wind (s) | Transport (s) | Wind + transport (s) | Total including output (s) |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 93.61 | 366.84 | 460.45 | 492.17 |
| 1 | 91.79 | 405.15 | 496.93 | 527.45 |
| 1 | 90.50 | 399.74 | 490.24 | 521.21 |
| 5 | 89.44 | 379.58 | 469.02 | 499.86 |

Runs were sequential on the same workstation with one BLAS thread.
The median for wind plus transport was 493.59 s with one thread
and 464.74 s with five, a reduction of 5.8%.
The carrier update fell from 70.89 to 30.14 s and the full vertical exchange
from 108.25 to 86.45 s. Wind preparation and some
time-step work remain serial. Timings include profiling overhead.

## Numerical checks

| Concentration | Maximum horizontal distance | Peak volume | First sampled hit | Clearance |
| --- | ---: | ---: | ---: | ---: |
| 0.5 vol% | 86.311 m | 2,020.449 m³ | 0.5 s | Still present at 30 s |
| 4 vol% | 20.691 m | 115.842 m³ | 0.5 s | 18.5 s |

Peak distance and peak volume can occur at different times. Distance uses the
horizontal separation of the source and each qualifying fluid-cell center.
Across all four runs the complete distance and volume series matched the
archived reference. The domain and four passages each had 61 sampled values
including time zero. All 305 classifications at or above 4 vol% agreed.
The last interval-mean concentration field and cumulative passage masses
also matched. These are comparisons between numerical paths on one machine.

## Local versus shared time stepping

Before the kernel optimizations, the surge case took 45 min 24 s on a common
clock and 21 min 32 s with local stepping, including the two wind projections.
The 305 sampled 4 vol% decisions were the same. Peak cloud volumes were
115.50 and 115.84 m³ respectively. Local time stepping changes the numerical
update, so agreement of a threshold decision does not imply identical fields.
The table above compares thread counts on the later local solver only.

## How the mesh affects interpretation

In a separate shutdown case without a surge, extending the computational
domain removed sampled contact at 0.5 vol%. The maximum reach increased from
61.19 to 85.93 m while the maximum volume changed by less than 0.04%.
Check the boundary flags before using the reported distance.

Moving only the eastern edge of the fine block from x = 84 to 77 m kept all
244 passage classifications and changed the cumulative net mass by at most
0.23% per passage. Peak 4 vol% volume fell from 72.98 to 69.64 m³ and
clearance advanced by one output interval (0.5 s). A mesh chosen for passage
classification may therefore give a different whole-domain hazard volume.
