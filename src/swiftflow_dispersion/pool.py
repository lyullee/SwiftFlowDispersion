"""Reduced-order spreading and evaporation of a shallow cryogenic pool."""

from dataclasses import dataclass
from math import pi, sqrt

import numpy as np
from scipy.special import erfcx

from .moisture import CP_LIQUID, FUSION_J_KG, TRIPLE_K
from .transport import ReleaseHistory


@dataclass(frozen=True)
class PoolSpreading:
    """A minimum effective film depth and a gravity-current front Froude number."""

    minimum_depth_m: float
    front_froude: float = 1.
    max_step_s: float = .25

    def __post_init__(self):
        settings = self.minimum_depth_m, self.front_froude, self.max_step_s
        if not np.isfinite(settings).all() or min(settings) <= 0.:
            raise ValueError("Pool spreading needs a positive depth, front Froude number and step")


@dataclass(frozen=True)
class PoolEvolution:
    vapor: ReleaseHistory
    inventory_kg: tuple[float, ...]
    radius_m: tuple[float, ...]
    heat_used_j: float
    rain_heat_used_j: float


def film_energy(ages, area, effusivity, superheat, coefficient):
    """Integrate the semi-infinite substrate flux at a Robin boundary."""
    if not (coefficient and effusivity and superheat):
        return np.zeros_like(ages)
    beta = coefficient * np.sqrt(ages) / effusivity
    heat = np.empty_like(beta)
    small = beta < 1e-3
    b = beta[small]
    heat[small] = b**2 * (1. - 4. * b / (3. * sqrt(pi)) + .5 * b**2)
    b = beta[~small]
    heat[~small] = erfcx(b) - 1. + 2. * b / sqrt(pi)
    return area * superheat * (effusivity**2 / coefficient) * heat


def evolve_pool(liquid, flash, pool, spreading, liquid_density_kg_m3, duration_s):
    """Integrate a circular front, annular substrate ages and liquid inventory.

    For volume V and radius R, the gravity-current closure is
    dR/dt = Fr sqrt(g V/pi)/R. Integrating R squared avoids the initial
    point-source singularity. The available film and containment limit the
    advancing front. Dry annuli restart their exposure clock when rewetted.
    """
    if (not np.isfinite(liquid_density_kg_m3) or liquid_density_kg_m3 <= 0.
            or pool.area_m2 <= 0.):
        raise ValueError("A spreading pool needs positive liquid density and containment area")
    edges = np.unique(np.r_[np.arange(0., duration_s, spreading.max_step_s), liquid.edges_s, duration_s])
    feed_edges = np.asarray(liquid.edges_s)
    # At most one annulus is added per time step. Store its area and wet
    # time in contiguous arrays so the heat calculation can use views.
    annulus_area = np.empty(len(edges) - 1)
    annulus_wet_time = np.empty_like(annulus_area)
    active_annuli = 0
    mass = area = heat_used = rain_used = 0.
    gas_rates, inventory, radius = [], [0.], [0.]
    thermal_drive = max(0., pool.ground_temperature_k - flash.saturation_temperature_k)
    conduction = 2. * pool.effusivity_j_m2_k_sqrt_s * thermal_drive / sqrt(pi)
    rain_flux = (pool.rainfall_mm_h / 3600.
                 * (FUSION_J_KG + CP_LIQUID * (pool.rain_temperature_k - TRIPLE_K)))
    film_mass_per_m2 = liquid_density_kg_m3 * spreading.minimum_depth_m
    for start, end in zip(edges[:-1], edges[1:]):
        step = end - start
        i = np.searchsorted(feed_edges, start, side="right") - 1
        received = step * liquid.rates_kg_s[i] if 0 <= i < len(liquid.rates_kg_s) else 0.
        mean_volume = (mass + .5 * received) / liquid_density_kg_m3
        mass += received
        if mass > 0.:
            front_area = area + 2. * spreading.front_froude * sqrt(pi * 9.80665 * mean_volume) * step
            active_area = min(pool.area_m2, front_area, mass / film_mass_per_m2)
            if active_area > area:
                annulus_area[active_annuli] = active_area - area
                annulus_wet_time[active_annuli] = start + .5 * step
                active_annuli += 1
            area = active_area
        substrate = 0.
        if active_annuli and conduction:
            areas = annulus_area[:active_annuli]
            wet_times = annulus_wet_time[:active_annuli]
            ages = np.maximum(np.stack((start - wet_times, end - wet_times)), 0.)
            if pool.film_coefficient_w_m2_k is None:
                flux_integral = conduction * np.sqrt(ages)
            else:
                flux_integral = film_energy(ages, 1., pool.effusivity_j_m2_k_sqrt_s,
                                            thermal_drive, pool.film_coefficient_w_m2_k)
            substrate = float(np.dot(areas, np.maximum(0., flux_integral[1] - flux_integral[0])))
        rain = rain_flux * area * step
        evaporated = min(mass, (substrate + rain) / flash.latent_heat_j_kg)
        mass -= evaporated
        used = evaporated * flash.latent_heat_j_kg
        heat_used += used
        rain_used += min(rain, max(0., used - substrate))
        target_area = min(area, mass / film_mass_per_m2)
        while active_annuli and area > target_area:
            retreat = area - target_area
            outer = active_annuli - 1
            if annulus_area[outer] <= retreat:
                area -= annulus_area[outer]
                active_annuli -= 1
            else:
                annulus_area[outer] -= retreat
                break
        area = target_area
        gas_rates.append(evaporated / step)
        inventory.append(mass)
        radius.append(sqrt(area / pi))
    return PoolEvolution(ReleaseHistory(tuple(edges), tuple(gas_rates)), tuple(inventory),
                         tuple(radius), heat_used, rain_used)
