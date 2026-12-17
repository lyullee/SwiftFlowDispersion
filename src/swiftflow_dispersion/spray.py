"""Unshielded, single-diameter cryogenic droplets as a gas source."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .transport import ReleaseHistory


@dataclass(frozen=True)
class DropletFlight:
    vapor_cells: list[tuple[tuple[int, int, int], float, float]]
    ground_fraction: float = 0.
    ground_time_s: float = 0.
    ground_xy_m: tuple[float, float] | None = None


def droplet_vapor_cells(grid, solid, position, velocity, wind, *, diameter_m,
                        liquid_density, saturation_k, air_k, pressure_pa, latent_heat):
    """Return (cell, vaporized mass fraction, mean flight time) before interception.

    Spatially uniform crossflow and film properties represent isolated drops
    after breakup. Unvaporized liquid at solid/ground interception is retained
    in the uncaptured liquid budget, with no secondary evaporation.
    """
    if air_k <= saturation_k:
        raise ValueError("Air temperature must be above saturation for spray evaporation")
    return trace_droplet(grid, solid, position, velocity, wind, diameter_m=diameter_m,
                         liquid_density=liquid_density, saturation_k=saturation_k, air_k=air_k,
                         pressure_pa=pressure_pa, latent_heat=latent_heat).vapor_cells


def droplet_drag_rate(reynolds, viscosity, liquid_density, diameter, gas_density, slip):
    """Inverse response time for a spherical droplet."""
    if reynolds < 1000.:
        return 18. * viscosity * (1. + .15 * reynolds**.687) / (liquid_density * diameter**2)
    return .33 * gas_density * slip / (liquid_density * diameter)


def droplet_nusselt(reynolds, prandtl):
    """Ranz–Marshall heat transfer for a spherical droplet."""
    return 2. + .6 * np.sqrt(reynolds) * prandtl**(1 / 3)


def trace_droplet(grid, solid, position, velocity, wind, *, diameter_m,
                  liquid_density, saturation_k, air_k, pressure_pa, latent_heat,
                  vapor_deposition="cell", air_mixing=None, air_probe=None, air_probe_minimum_k=None):
    """Track gas evolved in each fluid cell and residual liquid at ground contact."""
    deposition_axes = {"cell": None, "vertical_linear": 2, "x_linear": 0}
    if vapor_deposition not in deposition_axes:
        raise ValueError("Invalid spray vapor deposition")
    deposition_axis = deposition_axes[vapor_deposition]
    parameters = [diameter_m, liquid_density, saturation_k, air_k, pressure_pa, latent_heat]
    if not np.isfinite(parameters).all() or min(parameters) <= 0:
        raise ValueError("Spray inputs require finite positive properties")
    position, velocity, wind = (np.asarray(value, dtype=float) for value in (position, velocity, wind))
    if any(value.shape != (3,) or not np.isfinite(value).all() for value in (position, velocity, wind)):
        raise ValueError("Spray position and velocities must be finite three-vectors")
    spacing = np.asarray(grid.spacing_m)

    def fluid_cell(point):
        cell = tuple(np.floor(point / spacing).astype(int).tolist())
        if all(0 <= i < n for i, n in zip(cell, grid.cells, strict=True)) and not solid[cell[::-1]]:
            return cell
        return None

    if position[2] <= 0.:
        if position[2] == 0. and fluid_cell(position) is not None:
            return DropletFlight([], 1., 0., tuple(position[:2]))
        return DropletFlight([])
    if air_probe is not None and (not callable(air_probe) or air_mixing is not None
                                  or air_probe_minimum_k is None or not np.isfinite(air_probe_minimum_k)
                                  or air_probe_minimum_k <= saturation_k):
        raise ValueError("A carrier temperature probe requires a finite warm lower bound and exclusive use")
    if air_k <= saturation_k and air_mixing is None and air_probe is None:
        raise ValueError("Air temperature must be above saturation for spray evaporation")
    prandtl = .71

    def film_properties(local_air_k):
        film_k = (local_air_k + saturation_k) / 2
        density = pressure_pa / (287.05 * film_k)
        viscosity = 1.716e-5 * (film_k / 273.15) ** 1.5 * (273.15 + 110.4) / (film_k + 110.4)
        return density, viscosity, viscosity * 1005. / prandtl

    bound_air_k = air_k if air_probe is None else air_probe_minimum_k
    bound_delay = 0.
    if air_mixing is not None:
        ambient_k, radius, entrainment = air_mixing
        if (not np.isfinite(air_mixing).all() or ambient_k <= saturation_k or not saturation_k <= air_k <= ambient_k
                or min(radius, entrainment) <= 0.):
            raise ValueError("Provide a valid ambient temperature, thermal radius and entrainment")
        excess = velocity - wind
        slip0 = np.linalg.norm(excess)
        dilution_rate = 4. * entrainment * slip0 / radius
        if dilution_rate > 0.:
            axis = excess / slip0
            # Beyond this flight time, bulk mixing has halved the initial
            # temperature deficit even for a drop that remains on the axis.
            bound_delay = 3. / dilution_rate
            bound_air_k = (air_k + ambient_k) / 2.
        elif air_k <= saturation_k:
            raise ValueError("Saturated stagnant spray lacks a finite heating bound")
    initial_properties = film_properties(air_k)
    original_d2 = diameter_m**2
    cutoff_d2 = original_d2 * .0025

    def rate(time, state):
        local_air_k = air_k
        air_density, viscosity, conductivity = initial_properties
        if air_mixing is not None and dilution_rate > 0.:
            scale = np.sqrt(1. + dilution_rate * time)
            center = position + wind * time + excess * (2. * time / (1. + scale))
            delta = state[:3] - center
            transverse = delta - np.dot(delta, axis) * axis
            core_weight = np.exp(-np.dot(transverse, transverse) / (radius * scale)**2)
            local_air_k = ambient_k - (ambient_k - air_k) * core_weight / scale
            air_density, viscosity, conductivity = film_properties(local_air_k)
        elif air_probe is not None:
            local_air_k = air_probe(time, state[:3])
            if not np.isfinite(local_air_k) or local_air_k < air_probe_minimum_k:
                raise ValueError("Carrier probe temperature is below its declared lower bound")
            air_density, viscosity, conductivity = film_properties(local_air_k)
        diameter = np.sqrt(max(state[6], cutoff_d2))
        relative = state[3:6] - wind
        slip = np.linalg.norm(relative)
        reynolds = air_density * diameter * slip / viscosity
        drag = droplet_drag_rate(reynolds, viscosity, liquid_density, diameter, air_density, slip)
        acceleration = -drag * relative
        acceleration[2] -= 9.80665 * (1. - air_density / liquid_density)
        nusselt = droplet_nusselt(reynolds, prandtl)
        d2_rate = -4. * nusselt * conductivity * (local_air_k - saturation_k) / (liquid_density * latent_heat)
        return np.concatenate((state[3:6], acceleration, [d2_rate]))

    def impact(_time, state):
        return state[2]

    def evaporated(_time, state):
        return state[6] - cutoff_d2

    impact.terminal = evaporated.terminal = True
    impact.direction = evaporated.direction = -1
    # Still-air heat transfer gives an upper bound to the evaporation lifetime.
    _, _, bound_conductivity = film_properties(bound_air_k)
    lifetime = bound_delay + original_d2 * liquid_density * latent_heat / (
        8. * bound_conductivity * (bound_air_k - saturation_k))
    initial = np.r_[position, velocity, original_d2]
    solution = solve_ivp(rate, (0., lifetime), initial, method="Radau", dense_output=True,
                         events=(impact, evaporated), rtol=1e-6,
                         atol=[1e-8] * 6 + [cutoff_d2 * 1e-3])
    if not solution.success:
        raise RuntimeError(f"Droplet trajectory integration failed: {solution.message}")
    speed_bound = max(np.linalg.norm(velocity), np.linalg.norm(wind), 1.) + 9.80665 * solution.t[-1]
    count = max(1, int(np.ceil(solution.t[-1] * speed_bound / (.1 * spacing.min()))))
    times = np.linspace(0., solution.t[-1], count + 1)
    computed = solution.sol(times)
    midpoint = solution.sol((times[1:] + times[:-1]) / 2)[:3]
    remaining = np.clip(computed[6] / original_d2, 0., 1.)**1.5
    if len(solution.t_events[1]):
        remaining[-1] = 0.
    by_cell = defaultdict(lambda: [0., 0., 0.])
    intercepted = False
    for index, point in enumerate(midpoint.T):
        cell = fluid_cell(point)
        if cell is None:
            intercepted = True
            break
        evaporated_fraction = max(0., remaining[index] - remaining[index + 1])
        by_cell[cell][0] += evaporated_fraction
        by_cell[cell][1] += evaporated_fraction * (times[index] + times[index + 1]) / 2
        if deposition_axis is not None:
            by_cell[cell][2] += evaporated_fraction * point[deposition_axis]
    vapor = []
    for cell, (fraction, age, location_moment) in by_cell.items():
        if fraction <= 0.:
            continue
        mean_age = age / fraction
        if deposition_axis is None:
            vapor.append((cell, fraction, mean_age))
            continue
        # Keep the clock of the original contribution while redistributing
        # its mass between the two fluid centers bracketing its centroid.
        axis = deposition_axis
        offset = location_moment / (fraction * spacing[axis]) - (cell[axis] + .5)
        adjacent = cell[axis] + (1 if offset > 0. else -1)
        neighbor = (*cell[:axis], adjacent, *cell[axis + 1:])
        if 0 <= adjacent < grid.cells[axis] and not solid[neighbor[::-1]]:
            share = min(abs(offset), .5)
            if share > 0.:
                vapor.append((neighbor, fraction * share, mean_age))
                fraction *= 1. - share
        vapor.append((cell, fraction, mean_age))
    if not intercepted and len(solution.t_events[0]):
        point = solution.y_events[0][0, :3].copy()
        point[2] = 0.
        if fluid_cell(point) is not None:
            return DropletFlight(vapor, float(remaining[-1]), float(times[-1]), tuple(point[:2]))
    return DropletFlight(vapor)


def delayed_release(feed, rates, delay_s, duration_s):
    """Delay a piecewise-constant rate, retaining only vapor arriving by shutdown."""
    edges = np.asarray(feed.edges_s) + delay_s
    clipped = min(np.searchsorted(edges, duration_s, side="left"), len(rates))
    if not clipped:
        return None
    return ReleaseHistory((*edges[:clipped], min(edges[clipped], duration_s)), tuple(rates[:clipped]))
