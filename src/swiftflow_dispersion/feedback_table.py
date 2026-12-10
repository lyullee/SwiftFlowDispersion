"""Cached temperature and density evaluation for repeated plume substeps."""

import numpy as np

from .moisture import CP_H2, M_H2, R


def make_feedback_lookup(diagnose, ambient_k, pressure_pa, minimum_inlet_k, *,
                         mass_points=384, temperature_points=96, compile_lookup=False,
                         maximum_cold_j_kg=None, parallel_lookup=False):
    """Tabulate the fixed ambient case in mass density and inlet enthalpy.

    Invalid interpolation corners and queries outside the table are evaluated
    directly. The table is for feedback only; output diagnostics use the EOS.
    The optional compiled evaluator uses the same table and fallback rules.
    """
    if not 0 < minimum_inlet_k < ambient_k or pressure_pa <= 0:
        raise ValueError("Feedback table requires a cold inlet at positive pressure")
    upper_mass = 1.05 * pressure_pa * M_H2 / (R * minimum_inlet_k)
    masses = np.concatenate(([0.], np.geomspace(upper_mass * 1e-8, upper_mass, mass_points)))
    temperatures = np.linspace(minimum_inlet_k, ambient_k, temperature_points)
    if maximum_cold_j_kg is not None:
        if not np.isfinite(maximum_cold_j_kg) or maximum_cold_j_kg < 0.:
            raise ValueError("Feedback table cold content bound must be finite and nonnegative")
        # The equivalent temperature indexes cold content, including any
        # entrained air deficit. It is not used as a thermodynamic temperature.
        lower = ambient_k - maximum_cold_j_kg / CP_H2
        if lower < minimum_inlet_k:
            width = temperatures[1] - temperatures[0]
            count = int(min(np.ceil((minimum_inlet_k - lower) / width), temperature_points))
            extension = np.linspace(min(lower, minimum_inlet_k - count * width), minimum_inlet_k,
                                    count + 1)[:-1]
            temperatures = np.concatenate((extension, temperatures))
    mass_grid, inlet_grid = np.meshgrid(masses, temperatures, indexing="ij")
    tables = np.asarray(diagnose(mass_grid, CP_H2 * mass_grid * (ambient_k - inlet_grid))[1:3])
    if compile_lookup:
        from numba import get_num_threads

        from .fast_flux import feedback_interpolate, feedback_interpolate_parallel

        workers = get_num_threads() if parallel_lookup else 1
        parallel_minimum = max(4096, 2048 * workers)

        def compiled_lookup(mass, cold):
            flat_mass, flat_cold = mass.ravel(), cold.ravel()
            args = flat_mass, flat_cold, ambient_k, CP_H2, masses, temperatures, tables
            if workers > 1 and flat_mass.size >= parallel_minimum:
                values, fallback = feedback_interpolate_parallel(*args, workers)
            else:
                values, fallback = feedback_interpolate(*args)
            if fallback.any():
                values[:, fallback] = diagnose(flat_mass[fallback], flat_cold[fallback])[1:3]
            return None, values[0].reshape(mass.shape), values[1].reshape(mass.shape)

        return compiled_lookup

    def lookup(mass, cold):
        specific = np.divide(cold, CP_H2 * mass, out=np.zeros_like(mass), where=mass > 0)
        inlet = ambient_k - specific
        valid_query = ((mass >= 0) & (mass <= masses[-1])
                       & (inlet >= temperatures[0] - 1e-9) & (inlet <= temperatures[-1] + 1e-9))
        clipped_inlet = np.clip(inlet, temperatures[0], temperatures[-1])
        clipped_mass = np.clip(mass, masses[0], masses[-1])
        i = np.clip(np.searchsorted(masses, clipped_mass, side="right") - 1, 0, len(masses) - 2)
        j = np.clip(np.searchsorted(temperatures, clipped_inlet, side="right") - 1, 0, len(temperatures) - 2)
        a = (clipped_mass - masses[i]) / (masses[i + 1] - masses[i])
        b = (clipped_inlet - temperatures[j]) / (temperatures[j + 1] - temperatures[j])
        result = ((1 - a) * ((1 - b) * tables[:, i, j] + b * tables[:, i, j + 1])
                  + a * ((1 - b) * tables[:, i + 1, j] + b * tables[:, i + 1, j + 1]))
        fallback = ~valid_query | ~np.isfinite(result).all(axis=0)
        if np.any(fallback):
            result[:, fallback] = diagnose(mass[fallback], cold[fallback])[1:3]
        return None, result[0], result[1]

    return lookup
