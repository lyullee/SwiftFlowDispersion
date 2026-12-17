"""Independent equilibrium flash and fixed-area, conduction-fed pool."""

from dataclasses import dataclass
from math import exp, expm1, pi, sqrt

import numpy as np

from .moisture import CP_AIR, CP_H2, CP_LIQUID, FUSION_J_KG, M_AIR, M_H2, R, TRIPLE_K
from .pool import PoolEvolution, evolve_pool, film_energy
from .transport import ReleaseHistory


@dataclass(frozen=True)
class FlashState:
    vapor_mass_fraction: float
    vapor_temperature_k: float
    saturation_temperature_k: float
    latent_heat_j_kg: float


def hydrogen_flash(upstream_pressure_pa, upstream_temperature_k, ambient_pressure_pa, *,
                   fluid="Hydrogen", expansion="isenthalpic", upstream_enthalpy_j_kg=None):
    """Compute an equilibrium pressure reduction using a pure-H2 EOS."""
    states = (upstream_pressure_pa, ambient_pressure_pa)
    if (not np.isfinite(states).all() or min(states) <= 0
            or upstream_pressure_pa < ambient_pressure_pa
            or (upstream_temperature_k is not None
                and (not np.isfinite(upstream_temperature_k) or upstream_temperature_k <= 0))):
        raise ValueError("Invalid flash pressure or temperature")
    from CoolProp.CoolProp import PropsSI

    inlet_basis, inlet_value = ("Q", 0.) if upstream_temperature_k is None else ("T", upstream_temperature_k)
    if upstream_enthalpy_j_kg is not None:
        if (not np.isfinite(upstream_enthalpy_j_kg) or upstream_temperature_k is not None
                or expansion != "isenthalpic"):
            raise ValueError("Specified upstream enthalpy requires isenthalpic expansion and no inlet temperature")
        h0 = float(upstream_enthalpy_j_kg)
    elif expansion == "isenthalpic":
        h0 = PropsSI("Hmass", "P", upstream_pressure_pa, inlet_basis, inlet_value, fluid)
    elif expansion == "isentropic":
        entropy = PropsSI("Smass", "P", upstream_pressure_pa, inlet_basis, inlet_value, fluid)
        h0 = PropsSI("Hmass", "P", ambient_pressure_pa, "Smass", entropy, fluid)
    else:
        raise ValueError(f"Unsupported hydrogen expansion: {expansion}")
    liquid = PropsSI("Hmass", "P", ambient_pressure_pa, "Q", 0., fluid)
    vapor = PropsSI("Hmass", "P", ambient_pressure_pa, "Q", 1., fluid)
    saturation = PropsSI("T", "P", ambient_pressure_pa, "Q", 1., fluid)
    latent = vapor - liquid
    fraction = max(0., min(1., (h0 - liquid) / latent))
    temperature = (PropsSI("T", "P", ambient_pressure_pa, "Hmass", h0, fluid)
                   if h0 > vapor else saturation)
    return FlashState(fraction, temperature, saturation, latent)


@dataclass(frozen=True)
class PoolSettings:
    area_m2: float
    effusivity_j_m2_k_sqrt_s: float
    ground_temperature_k: float
    capture_fraction: float
    rainfall_mm_h: float = 0.
    rain_temperature_k: float = TRIPLE_K
    film_coefficient_w_m2_k: float | None = None
    plate_areal_heat_capacity_j_m2_k: float | None = None
    plate_back_coefficient_w_m2_k: float = 0.

    def __post_init__(self):
        values = (self.area_m2, self.effusivity_j_m2_k_sqrt_s, self.ground_temperature_k,
                  self.capture_fraction, self.rainfall_mm_h, self.rain_temperature_k)
        if (not np.isfinite(values).all() or min(values[:2]) < 0 or self.ground_temperature_k <= 0
                or not 0 <= self.capture_fraction <= 1 or self.rainfall_mm_h < 0
                or self.rainfall_mm_h > 0 and self.rain_temperature_k < TRIPLE_K):
            raise ValueError("Invalid fixed-area pool settings")
        film = self.film_coefficient_w_m2_k
        if film is not None and (not np.isfinite(film) or film < 0.):
            raise ValueError("Pool film coefficient must be finite and nonnegative")
        capacity = self.plate_areal_heat_capacity_j_m2_k
        back = self.plate_back_coefficient_w_m2_k
        if (not np.isfinite(back) or back < 0. or (capacity is None and back)
                or (capacity is not None and (not np.isfinite(capacity) or capacity <= 0. or not film))):
            raise ValueError("A finite pool plate requires positive heat capacity and film coefficient")


@dataclass(frozen=True)
class HydrogenSource:
    direct_vapor: ReleaseHistory
    pool_vapor: ReleaseHistory
    supplied_kg: float
    retained_liquid_kg: float
    uncaptured_liquid_kg: float
    pool_heat_used_j: float
    pool_rain_heat_used_j: float = 0.
    pool_evolution: PoolEvolution | None = None

    @property
    def balance_error_kg(self):
        return (self.supplied_kg - self.direct_vapor.supplied_mass_kg
                - self.pool_vapor.supplied_mass_kg - self.retained_liquid_kg
                - self.uncaptured_liquid_kg)


def pool_film_coefficient(flash, pressure_pa, wall_k, fluid="Hydrogen"):
    """Estimate an initial stable film coefficient for a horizontal pool."""
    liquid_k = flash.saturation_temperature_k
    superheat = wall_k - liquid_k
    if superheat <= 0.:
        return 0.
    from CoolProp.CoolProp import PropsSI

    film_k = (wall_k + liquid_k) / 2.
    rho_g, viscosity, conductivity, cp = (
        PropsSI(key, "P", pressure_pa, "T", film_k, fluid)
        for key in ("Dmass", "viscosity", "conductivity", "Cpmass")
    )
    rho_l = PropsSI("Dmass", "P", pressure_pa, "Q", 0., fluid)
    tension = PropsSI("surface_tension", "P", pressure_pa, "Q", 0., fluid)
    buoyancy = 9.80665 * (rho_l - rho_g)
    capillary_length = sqrt(tension / buoyancy)
    latent = flash.latent_heat_j_kg + .4 * cp * superheat
    return float(.425 * (conductivity**3 * rho_g * buoyancy * latent /
                         (viscosity * superheat * capillary_length))**.25)


def partition_release(feed, flash, pool, duration_s, integration_interval_s, *, vapor_fractions=None,
                      spreading=None, liquid_density_kg_m3=None):
    """Return conservative direct vapor, re-evaporated and liquid budgets.

    Ground heating is integrated over each step from the semi-infinite
    conduction solution. Optional rain transfers cooling-to-freezing and
    fusion heat over the fixed pool footprint. Excess heat in an interval is
    unused when the available liquid inventory reaches zero.
    A supplied handoff fraction overrides flash-only partition by feed interval.
    """
    state = (flash.vapor_mass_fraction, flash.vapor_temperature_k,
             flash.saturation_temperature_k, flash.latent_heat_j_kg)
    if (not np.isfinite(state).all() or not 0 <= state[0] <= 1 or min(state[1:]) <= 0
            or not np.isfinite([duration_s, integration_interval_s]).all()
            or min(duration_s, integration_interval_s) <= 0 or feed.edges_s[-1] > duration_s):
        raise ValueError("Invalid flash state or release duration")
    fractions = np.full(len(feed.rates_kg_s), flash.vapor_mass_fraction) if vapor_fractions is None else np.asarray(
        vapor_fractions, dtype=float,
    )
    if (fractions.shape != (len(feed.rates_kg_s),) or not np.isfinite(fractions).all()
            or np.any((fractions < 0) | (fractions > 1))):
        raise ValueError("Expected a vapor fraction in [0,1] for each feed interval")
    vapor = ReleaseHistory(feed.edges_s, tuple(np.asarray(feed.rates_kg_s) * fractions))
    liquid_rates = np.asarray(feed.rates_kg_s) * (1 - fractions)
    if spreading is not None:
        if pool.plate_areal_heat_capacity_j_m2_k is not None:
            raise ValueError("Finite plate heat capacity requires a fixed wetted footprint")
        captured = ReleaseHistory(feed.edges_s, tuple(liquid_rates * pool.capture_fraction))
        moving = evolve_pool(captured, flash, pool, spreading, liquid_density_kg_m3, duration_s)
        return HydrogenSource(vapor, moving.vapor, feed.supplied_mass_kg, moving.inventory_kg[-1],
                              float(np.dot(np.diff(feed.edges_s), liquid_rates * (1. - pool.capture_fraction))),
                              moving.heat_used_j, moving.rain_heat_used_j, moving)
    changes = np.asarray(feed.edges_s)
    edges = np.unique(np.concatenate((np.arange(0, duration_s, integration_interval_s), changes, [duration_s])))
    rates = []
    inventory = uncaptured = heat_used = rain_heat_used = 0.
    arrival = next((t for t, rate in zip(feed.edges_s[:-1], liquid_rates, strict=True)
                    if rate * pool.capture_fraction > 0), duration_s)
    thermal_drive = max(0., pool.ground_temperature_k - flash.saturation_temperature_k)
    heating = 2 * pool.area_m2 * pool.effusivity_j_m2_k_sqrt_s * thermal_drive / sqrt(pi)
    film_heat = None
    plate_capacity = pool.plate_areal_heat_capacity_j_m2_k
    plate_temperature = pool.ground_temperature_k
    if pool.film_coefficient_w_m2_k is not None and plate_capacity is None:
        film_heat = np.diff(film_energy(np.maximum(edges - arrival, 0.), pool.area_m2,
                                             pool.effusivity_j_m2_k_sqrt_s, thermal_drive,
                                             pool.film_coefficient_w_m2_k))
    rain_power = (pool.area_m2 * pool.rainfall_mm_h / 3600.
                  * (FUSION_J_KG + CP_LIQUID * (pool.rain_temperature_k - TRIPLE_K)))
    for step, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        index = int(np.searchsorted(changes, start, side="right")) - 1
        liquid_rate = liquid_rates[index] if 0 <= index < len(liquid_rates) else 0.
        liquid = (end - start) * liquid_rate
        inventory += pool.capture_fraction * liquid
        uncaptured += (1 - pool.capture_fraction) * liquid
        if plate_capacity is None:
            energy = (heating * (sqrt(max(0., end - arrival)) - sqrt(max(0., start - arrival)))
                      if film_heat is None else max(0., film_heat[step]))
        else:
            dt = end - start
            # Replenish plate energy from the backing, then allow film boiling
            # to draw only the sensible heat that the plate can supply.
            plate_temperature = pool.ground_temperature_k + (
                (plate_temperature - pool.ground_temperature_k)
                * exp(-pool.plate_back_coefficient_w_m2_k * dt / plate_capacity)
            )
            fraction = -expm1(-pool.film_coefficient_w_m2_k * dt / plate_capacity)
            superheat = max(0., plate_temperature - flash.saturation_temperature_k)
            energy = pool.area_m2 * plate_capacity * superheat * fraction
        rain_energy = rain_power * (end - start)
        evaporated = min(inventory, (energy + rain_energy) / flash.latent_heat_j_kg)
        inventory -= evaporated
        used = evaporated * flash.latent_heat_j_kg
        if plate_capacity is not None and pool.area_m2:
            plate_temperature -= min(energy, used) / (pool.area_m2 * plate_capacity)
        heat_used += used
        rain_heat_used += min(rain_energy, max(0., used - energy))
        rates.append(evaporated / (end - start))
    return HydrogenSource(vapor, ReleaseHistory(tuple(edges), tuple(rates)),
                          feed.supplied_mass_kg, inventory, uncaptured, heat_used, rain_heat_used)


def ideal_dry_mixture(direct_kg_m3, pool_kg_m3, flash, ambient_temperature_k, pressure_pa, *,
                      cold_content_j_m3=None, compile_equilibrium=False):
    """Diagnostic vol%, temperature and density from mean vapor mass fields.

    The cell has a fixed volume and pressure. Solve enthalpy mixing and the
    ideal-gas relation algebraically for the remaining dry air. Condensation,
    external cloud heat transfer and density feedback are outside this model.
    """
    ambient = ambient_temperature_k
    temperatures = (ambient, flash.vapor_temperature_k, flash.saturation_temperature_k)
    if not np.isfinite([*temperatures, pressure_pa]).all() or min(*temperatures, pressure_pa) <= 0:
        raise ValueError("Invalid ambient state")
    concentration = np.asarray(direct_kg_m3 + pool_kg_m3, dtype=float)
    lower, upper = min(temperatures), max(temperatures)
    if compile_equilibrium and cold_content_j_m3 is not None:
        cold = np.asarray(cold_content_j_m3)
        if cold.shape == concentration.shape and cold.dtype == concentration.dtype:
            from .fast_flux import dry_equilibrium

            values = dry_equilibrium(concentration.ravel(), cold.ravel(), ambient, pressure_pa, lower, upper)
            return tuple(row.reshape(concentration.shape) for row in values)
    moles_h2 = concentration / M_H2
    pressure_over_r = pressure_pa / R
    capacity_h2 = CP_H2 * concentration
    capacity_per_mole_air = CP_AIR * M_AIR
    if cold_content_j_m3 is None:
        cold_content = CP_H2 * ((ambient - flash.vapor_temperature_k) * direct_kg_m3
                               + (ambient - flash.saturation_temperature_k) * pool_kg_m3)
    else:
        cold_content = np.asarray(cold_content_j_m3)

    # Clamp the energy to the configured temperature bracket before inversion.
    # This preserves the bounded equilibrium used by the iterative solver.
    lower_capacity = capacity_h2 + capacity_per_mole_air * np.maximum(0., pressure_over_r / lower - moles_h2)
    upper_capacity = capacity_h2 + capacity_per_mole_air * np.maximum(0., pressure_over_r / upper - moles_h2)
    energy = np.clip(cold_content, (ambient - upper) * upper_capacity, (ambient - lower) * lower_capacity)
    pure_temperature = np.clip(
        ambient - np.divide(energy, capacity_h2, out=np.zeros_like(energy), where=capacity_h2 > 0),
        lower, upper,
    )
    has_air = ((concentration > 0) | ((concentration == 0.) & (energy > 0.))) & (
        moles_h2 * pure_temperature < pressure_over_r
    )

    # For positive air content, C(T) = A + B/T. Substituting in
    # energy = (ambient - T) * C(T) gives a quadratic in T.
    # Rationalize its physical root to avoid cancellation near zero A.
    a = np.where(has_air, capacity_h2 - capacity_per_mole_air * moles_h2, 0.)
    b = capacity_per_mole_air * pressure_over_r
    q = np.where(has_air, energy, 0.) + b - a * ambient
    discriminant = np.maximum(0., q*q + 4*a*b*ambient)
    mixed_temperature = (2*b*ambient) / (q + np.sqrt(discriminant))
    temperature = np.where(has_air, np.clip(mixed_temperature, lower, upper), pure_temperature)
    total = pressure_over_r / temperature
    fraction = moles_h2 / total
    invalid = (fraction > 1 + 1e-8) | (concentration < 0) | ~np.isfinite(temperature)
    density = concentration + M_AIR * (total - moles_h2)
    return (np.where(invalid, np.nan, 100 * np.minimum(fraction, 1.)),
            np.where(invalid, np.nan, temperature), np.where(invalid, np.nan, density))
