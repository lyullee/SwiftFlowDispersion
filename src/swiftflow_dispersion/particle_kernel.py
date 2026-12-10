"""Compiled sampling and residence integrals for the particle transport."""

import numpy as np
from numba import njit


@njit(cache=True)
def walk(cells, segments, counts, neighbors, cumulative, wind_ends, output_ends, rng):
    integral = np.zeros((len(output_ends), 2, neighbors.shape[0]))
    retained_mass = exited_mass = retained_cold = exited_cold = 0.
    duration = output_ends[-1]
    for segment in range(len(segments)):
        start, end, mass, cold_per_kg = segments[segment]
        count = counts[segment]
        weight = mass / count
        cold = weight * cold_per_kg
        width = (end - start) / count
        outside = 0
        for particle in range(count):
            now = start + width * (particle + rng.random())
            cell = cells[segment]
            period = np.searchsorted(wind_ends, now, "right")
            frame = np.searchsorted(output_ends, now, "right")
            while now < duration:
                rates = cumulative[period, cell]
                total = rates[-1]
                clock_edge = min(wind_ends[period], duration)
                event = now + rng.exponential() / total if total > 0. else np.inf
                until = min(clock_edge, event)
                while now < until:
                    limit = min(until, output_ends[frame])
                    residence = limit - now
                    integral[frame, 0, cell] += residence * weight
                    integral[frame, 1, cell] += residence * cold
                    now = limit
                    if now == output_ends[frame]:
                        frame += 1
                if event < clock_edge:
                    target = min(rng.random() * total, np.nextafter(total, 0.))
                    direction = np.searchsorted(rates, target, "right")
                    cell = neighbors[cell, direction]
                    if cell < 0:
                        outside += 1
                        break
                else:
                    period += 1
        retained_mass += weight * (count - outside)
        exited_mass += weight * outside
        retained_cold += cold * (count - outside)
        exited_cold += cold * outside
    return integral, retained_mass, exited_mass, retained_cold, exited_cold
