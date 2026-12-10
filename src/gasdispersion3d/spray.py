"""Unshielded, single-diameter cryogenic droplets as a gas source."""

from collections import defaultdict

import numpy as np
from scipy.integrate import solve_ivp

from .transport import ReleaseHistory


def droplet_vapor_cells(grid, solid, position, velocity, wind, *, diameter_m,
                        liquid_density, saturation_k, air_k, pressure_pa, latent_heat):
    """Return (cell, vaporized mass fraction, mean flight time) before interception.

    Spatially uniform crossflow and film properties represent isolated drops
    after breakup. Unvaporized liquid at solid/ground interception is retained
    in the uncaptured liquid budget, with no secondary evaporation.
    """
    parameters = [diameter_m, liquid_density, saturation_k, air_k, pressure_pa, latent_heat]
    if not np.isfinite(parameters).all() or min(parameters) <= 0 or air_k <= saturation_k:
        raise ValueError("Spray inputs require positive properties and air above saturation")
    position, velocity, wind = (np.asarray(value, dtype=float) for value in (position, velocity, wind))
    if any(value.shape != (3,) or not np.isfinite(value).all() for value in (position, velocity, wind)):
        raise ValueError("Spray position and velocities must be finite three-vectors")
    if position[2] <= 0.:
        return []
    film_k = (air_k + saturation_k) / 2
    air_density = pressure_pa / (287.05 * film_k)
    viscosity = 1.716e-5 * (film_k / 273.15) ** 1.5 * (273.15 + 110.4) / (film_k + 110.4)
    prandtl = .71
    conductivity = viscosity * 1005. / prandtl
    original_d2 = diameter_m**2
    cutoff_d2 = original_d2 * .0025

    def rate(_time, state):
        diameter = np.sqrt(max(state[6], cutoff_d2))
        relative = state[3:6] - wind
        slip = np.linalg.norm(relative)
        reynolds = air_density * diameter * slip / viscosity
        drag = (18. * viscosity * (1. + .15 * reynolds**.687) / (liquid_density * diameter**2)
                if reynolds < 1000. else .33 * air_density * slip / (liquid_density * diameter))
        acceleration = -drag * relative
        acceleration[2] -= 9.80665 * (1. - air_density / liquid_density)
        nusselt = 2. + .6 * np.sqrt(reynolds) * prandtl**(1 / 3)
        d2_rate = -4. * nusselt * conductivity * (air_k - saturation_k) / (liquid_density * latent_heat)
        return np.concatenate((state[3:6], acceleration, [d2_rate]))

    def impact(_time, state):
        return state[2]

    def evaporated(_time, state):
        return state[6] - cutoff_d2

    impact.terminal = evaporated.terminal = True
    impact.direction = evaporated.direction = -1
    # Still-air heat transfer gives an upper bound to the evaporation lifetime.
    lifetime = original_d2 * liquid_density * latent_heat / (8. * conductivity * (air_k - saturation_k))
    initial = np.r_[position, velocity, original_d2]
    solution = solve_ivp(rate, (0., lifetime), initial, method="Radau", dense_output=True,
                         events=(impact, evaporated), rtol=1e-6,
                         atol=[1e-8] * 6 + [cutoff_d2 * 1e-3])
    if not solution.success:
        raise RuntimeError(f"Droplet trajectory integration failed: {solution.message}")
    spacing = np.asarray(grid.spacing_m)
    speed_bound = max(np.linalg.norm(velocity), np.linalg.norm(wind), 1.) + 9.80665 * solution.t[-1]
    count = max(1, int(np.ceil(solution.t[-1] * speed_bound / (.1 * spacing.min()))))
    times = np.linspace(0., solution.t[-1], count + 1)
    computed = solution.sol(times)
    midpoint = solution.sol((times[1:] + times[:-1]) / 2)[:3]
    remaining = np.clip(computed[6] / original_d2, 0., 1.)**1.5
    if len(solution.t_events[1]):
        remaining[-1] = 0.
    by_cell = defaultdict(lambda: [0., 0.])
    for index, point in enumerate(midpoint.T):
        cell = tuple(np.floor(point / spacing).astype(int).tolist())
        if any(not 0 <= i < n for i, n in zip(cell, grid.cells, strict=True)) or solid[cell[::-1]]:
            break
        evaporated_fraction = max(0., remaining[index] - remaining[index + 1])
        by_cell[cell][0] += evaporated_fraction
        by_cell[cell][1] += evaporated_fraction * (times[index] + times[index + 1]) / 2
    return [(cell, fraction, age / fraction) for cell, (fraction, age) in by_cell.items() if fraction > 0]


def delayed_release(feed, rates, delay_s, duration_s):
    """Delay a piecewise-constant rate, retaining only vapor arriving by shutdown."""
    edges = np.asarray(feed.edges_s) + delay_s
    clipped = min(np.searchsorted(edges, duration_s, side="left"), len(rates))
    if not clipped:
        return None
    return ReleaseHistory((*edges[:clipped], min(edges[clipped], duration_s)), tuple(rates[:clipped]))
