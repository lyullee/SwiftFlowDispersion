"""Pressure-matched integral jet with ambient-air entrainment."""

from dataclasses import dataclass
from math import log1p, pi, sqrt

import numpy as np
from scipy.integrate import solve_ivp

from .jet_droplets import coupled_droplet_exchange, drop_mass_quadrature, polydisperse_evaporated_fraction
from .jet_edge import JetEdgeProfile, PARABOLIC_SUPPORT_SCALE, reconstruct_edge
from .jet_intake import JetMixingBudget, audit_uniform_arc, log_wind_arc_exchange
from .jet_radial import JetRadialZones, reconstruct_radial_zones
from .jet_thermo import dry_jet_sensible_temperature, hydrogen_sensible_table
from .jet_wall import exposed_perimeter_ratio, wall_radius
from .moisture import CP_AIR, CP_H2, M_AIR, M_H2, R, TRIPLE_K, JetMoistAir


@dataclass(frozen=True)
class JetSection:
    xyz_m: tuple[float, float, float]
    flight_s: float
    radius_m: float
    hydrogen_volpct: float
    temperature_k: float = np.nan
    vapor_mass_fraction: float = np.nan
    entrained_air_kg_s: float = np.nan
    radial_zones: JetRadialZones | None = None
    edge_profile: JetEdgeProfile | None = None
    mixing_budget: JetMixingBudget | None = None


@dataclass(frozen=True)
class JetHandoff:
    position_xyz_m: tuple[float, float, float]
    direction_xyz: tuple[float, float, float]
    speed_m_s: float
    radius_m: float
    entrained_air_kg_s: float
    hydrogen_kg_s: float
    temperature_k: float
    vapor_mass_fraction: float
    air_enthalpy_deficit_w: float
    evaporation_power_w: float
    path_m: float
    ground_impact: bool
    centerline_xyz_m: tuple[tuple[float, float, float], ...]
    handoff_reason: str = "path_limit"
    travel_time_s: float = 0.
    carried_liquid_kg_s: float = 0.
    ground_attached: bool = False
    ground_heat_power_w: float = 0.
    sections: tuple[JetSection, ...] = ()
    ground_drag_force_n: float = 0.
    ground_contact_xyz_m: tuple[float, float, float] | None = None
    condensed_water_kg_s: float = 0.
    moist_air_enthalpy_deficit_w: float | None = None
    thermal_radius_m: float | None = None
    entrainment_heat_w: float | None = None
    wall_section_ground_z_m: float | None = None
    edge_cold_shape_fraction: float | None = None
    radial_zones: JetRadialZones | None = None
    dry_sensible_deficit_w: float | None = None


def _projected_entrainment_per_length(velocity, air, radius, rho_air, coefficient):
    speed = np.linalg.norm(velocity)
    if speed == 0.:
        return 2 * pi * radius * rho_air * coefficient * np.linalg.norm(air)
    direction = velocity / speed
    axial = np.dot(air, direction)
    perpendicular = np.linalg.norm(air - axial * direction)
    shear = 2 * pi * radius * rho_air * coefficient * abs(speed - axial)
    intercepted_air = 2 * radius * rho_air * perpendicular
    return max(shear, intercepted_air)


def _follow_weather(initial, carrier_flow, section, ground, path_limit_m, slip_ratio, rho_air,
                    entrainment_coefficient, departure_s, weather, drop_shrink_coefficient,
                    integral_buoyancy, retain_ground_jet, ground_z_m, ground_heat, profile, spatial_air,
                    ground_drag_roughness_m, projected_crossflow_entrainment, crossflow_roughness_m,
                    handoff_at_neutral_buoyancy, interfacial_exchange, wall_section, arc_wind_roughness,
                    entrainment_heating, entrainment_momentum, minimum_drop_ratio):
    """Integrate in flight time, with exact breaks at changes of ambient wind."""
    state = np.r_[initial, 0.]
    if drop_shrink_coefficient is not None:
        state = np.r_[state, 1.]
    heat_index = len(state)
    if ground_heat is not None:
        state = np.r_[state, 0.]
    mixing_index = len(state)
    if entrainment_heating:
        state = np.r_[state, 0.]
    if ground_drag_roughness_m:
        state = np.r_[state, 0.]
    centerline = [state[:3]]
    now = departure_s
    # Keep the final wind for the portion of a near-field flight beyond the
    # modeled horizon. The scenario separately accounts for its pending mass.
    weather = [*weather, (max(departure_s, weather[-1][0]) + path_limit_m / 1e-6, weather[-1][1])]
    reason = None
    attached = False
    contact = None
    reference_log = (log1p((initial[2] - ground_z_m) / crossflow_roughness_m)
                     if crossflow_roughness_m is not None else None)

    def accumulated_heat(current):
        wall_heat = max(0., current[heat_index]) if ground_heat is not None else 0.
        mixing_heat = max(0., current[mixing_index]) if entrainment_heating else 0.
        return wall_heat + mixing_heat

    def attach_to_ground(current):
        attached_state = current.copy()
        attached_state[2] = ground_z_m
        attached_state[6] = 0.
        centerline.append(attached_state[:3])
        return attached_state

    def path_end(_, current):
        return path_limit_m - current[7]

    path_end.terminal = True
    path_end.direction = -1

    def buoyancy_margin(_, current):
        drop_ratio = current[8] if drop_shrink_coefficient is not None else None
        heat = accumulated_heat(current)
        speed, _, radius, *_ = section(max(current[3], 0.), current[4:7], drop_ratio, heat)
        return rho_air * pi * radius**2 * speed - carrier_flow - current[3]

    buoyancy_margin.terminal = True
    buoyancy_margin.direction = 1
    for end, velocity_air in weather:
        if end <= now:
            continue
        air = np.asarray(velocity_air, dtype=float).copy()

        def crossflow(current, radius=0.):
            local = air if spatial_air is None else spatial_air(current[:3], air)
            if reference_log is not None:
                height = (2. * np.sqrt(2.) * radius / pi if attached
                          else max(0., current[2] - ground_z_m))
                local = local.copy()
                local[:2] *= log1p(height / crossflow_roughness_m) / reference_log
            if attached:
                local[2] = 0.
            return local

        def margin(_, current):
            velocity = current[4:7] / (carrier_flow + current[3])
            radius = 0.
            if attached and reference_log is not None:
                diameter_ratio_sq = current[8] if drop_shrink_coefficient is not None else None
                heat_power = accumulated_heat(current)
                radius = section(max(current[3], 0.), current[4:7], diameter_ratio_sq, heat_power)[2]
            local = crossflow(current, radius)
            target = 0. if slip_ratio is None else slip_ratio * np.linalg.norm(local)
            return min(np.linalg.norm(velocity - local) - target, np.linalg.norm(velocity) - 1e-6)

        margin.terminal = True
        margin.direction = -1
        def derivative(_, current):
            diameter_ratio_sq = current[8] if drop_shrink_coefficient is not None else None
            heat_power = accumulated_heat(current)
            entrained = max(current[3], 0.)
            speed, gas_k, radius, velocity, vapor_fraction, *_ = section(
                entrained, current[4:7], diameter_ratio_sq, heat_power,
            )
            local = crossflow(current, radius)
            momentum_scale = 1.
            if entrainment_momentum is not None:
                volume_flow = pi * radius**2 * speed
                gas_only = entrainment_momentum == "gas_bound"
                effective_rate = entrained + (carrier_flow * vapor_fraction if gas_only else carrier_flow)
                momentum_scale = sqrt(effective_rate / (rho_air * volume_flow))
                if gas_only:
                    # Preserve intake at the liquid interface before vapor is present.
                    momentum_scale = max(1., momentum_scale)

            def intake(gas_velocity):
                if projected_crossflow_entrainment:
                    per_length = _projected_entrainment_per_length(
                        gas_velocity, local, radius, rho_air, entrainment_coefficient,
                    )
                else:
                    per_length = (2 * pi * radius * rho_air * entrainment_coefficient
                                  * np.linalg.norm(gas_velocity - local))
                rate = speed * per_length * momentum_scale
                if attached:
                    return rate / np.sqrt(2.)
                if wall_section == "area_and_entrainment":
                    vertical_projection = np.linalg.norm(velocity[:2]) / speed
                    if vertical_projection > 0.:
                        height_in_plane = (current[2] - ground_z_m) / vertical_projection
                        return rate * exposed_perimeter_ratio(radius, height_in_plane)
                return rate

            active_drops = (diameter_ratio_sq is not None and diameter_ratio_sq > minimum_drop_ratio
                            and vapor_fraction < 1.)
            shrink = 0.
            if arc_wind_roughness is not None:
                arc_rates, arc_momentum, *arc_heat = log_wind_arc_exchange(
                    radius, current[2] - ground_z_m, np.linalg.norm(velocity[:2]) / speed,
                    velocity, local, arc_wind_roughness, initial[2] - ground_z_m, return_heat=entrainment_heating,
                )
                scale = entrainment_coefficient * rho_air * speed
                entrained_rate = float(arc_rates.sum()) * scale
                momentum_rate = arc_momentum * scale
                if active_drops:
                    shrink = drop_shrink_coefficient(gas_k)
            elif active_drops and interfacial_exchange is not None:
                entrained_rate, shrink = interfacial_exchange(
                    gas_k, diameter_ratio_sq, velocity, local, entrained, vapor_fraction, intake,
                )
                momentum_rate = local * entrained_rate
            else:
                entrained_rate = intake(velocity)
                if active_drops:
                    shrink = drop_shrink_coefficient(gas_k)
                momentum_rate = local * entrained_rate
            ground_drag_rate = 0.
            if attached and ground_drag_roughness_m:
                wall_radius = np.sqrt(2.) * radius
                centroid_height = 4. * wall_radius / (3. * pi)
                friction_speed = .41 * speed / np.log1p(centroid_height / ground_drag_roughness_m)
                mixture_density = (carrier_flow + current[3]) / (pi * radius**2 * speed)
                # Wall stress acts across the contact width. Multiplying
                # by axial speed converts its per-length force to dM/dt.
                ground_drag_rate = mixture_density * friction_speed**2 * (2. * wall_radius) * speed
                momentum_rate[:2] -= ground_drag_rate * velocity[:2] / speed
            if integral_buoyancy and not attached:
                volume_flow = pi * radius**2 * speed
                momentum_rate[2] += 9.80665 * (rho_air * volume_flow - carrier_flow - current[3])
            rates = np.r_[velocity, entrained_rate, momentum_rate, speed]
            if diameter_ratio_sq is not None:
                # Preserve the legacy droplet-size integration after energy-limited saturation.
                if interfacial_exchange is None and diameter_ratio_sq > minimum_drop_ratio and not active_drops:
                    shrink = drop_shrink_coefficient(gas_k)
                rates = np.r_[rates, shrink]
            if ground_heat is not None:
                coefficient, ground_k = ground_heat
                contact_width = 2. * np.sqrt(2.) * radius
                heat_rate = coefficient * contact_width * max(0., ground_k - gas_k) * speed if attached else 0.
                rates = np.r_[rates, heat_rate]
            if entrainment_heating:
                if arc_wind_roughness is not None:
                    mixing_heat_rate = arc_heat[0] * scale
                else:
                    slip = velocity - local
                    mixing_heat_rate = .5 * entrained_rate * np.dot(slip, slip)
                rates = np.r_[rates, mixing_heat_rate]
            if ground_drag_roughness_m:
                rates = np.r_[rates, ground_drag_rate]
            return rates

        while now < end:
            if not attached and retain_ground_jet and ground(now, state) <= 0.:
                contact = tuple(map(float, state[:3]))
                state = attach_to_ground(state)
                attached = True
            if attached:
                air[2] = 0.
                if handoff_at_neutral_buoyancy and buoyancy_margin(now, state) >= 0.:
                    reason = "neutral_buoyancy"
                    break
            if margin(now, state) <= 0.:
                reason = "crossflow"
                break
            events = {"path_limit": path_end, "crossflow": margin}
            if not attached:
                events = {"ground_impact": ground, **events}
            elif handoff_at_neutral_buoyancy:
                events["neutral_buoyancy"] = buoyancy_margin
            solution = solve_ivp(derivative, (now, end), state, events=tuple(events.values()),
                                 rtol=1e-7, atol=1e-9)
            if not solution.success:
                raise RuntimeError(solution.message)
            if profile is not None:
                profile.extend((float(time - departure_s), current.copy(), attached, air.copy())
                               for time, current in zip(solution.t, solution.y.T, strict=True))
            state = solution.y[:, -1]
            now = float(solution.t[-1])
            centerline.extend(solution.y[:3, 1:].T)
            if solution.status != 1:
                break
            label = next(label for label, times in zip(events, solution.t_events, strict=True) if len(times))
            horizontal_speed = np.linalg.norm(state[4:6]) / (carrier_flow + state[3])
            if label == "ground_impact":
                contact = tuple(map(float, state[:3]))
            if label != "ground_impact" or not retain_ground_jet or horizontal_speed <= 1e-6:
                reason = label
                break
            state = attach_to_ground(state)
            attached = True
        if reason is not None:
            break
    if reason is None:
        raise RuntimeError("Jet reached neither a handoff nor the spatial path limit")
    final_ratio = float(state[8]) if drop_shrink_coefficient is not None else None
    final_heat = max(0., float(state[heat_index])) if ground_heat is not None else 0.
    mixing_heat = max(0., float(state[mixing_index])) if entrainment_heating else None
    final_drag = max(0., float(state[-1])) if ground_drag_roughness_m else 0.
    return (float(state[7]), np.asarray(centerline), state[:7], reason, now - departure_s,
            final_ratio, attached, final_heat, final_drag, contact, mixing_heat)


def integrate_gas_jet(start_xyz_m, direction_xyz, hydrogen_kg_s, exit_speed_m_s,
                      inlet_temperature_k, ambient_temperature_k, ambient_pressure_pa,
                      ambient_velocity_xyz_m_s, path_limit_m, *, entrainment_coefficient,
                      ground_z_m=0., initial_vapor_fraction=1., latent_heat_j_kg=None,
                      liquid_density_kg_m3=None, handoff_slip_ratio=None, compute_travel_time=False,
                      carried_liquid_kg_s=0., departure_s=0., weather_in_flight=None,
                      interfacial_drop_diameter_m=None, integral_buoyancy=False, retain_ground_jet=False,
                      ground_heat_w_m2_k=0., ground_temperature_k=None, record_sections=False,
                      crossflow_blend_xy_m=None, ground_drag_roughness_m=0., finite_ground_contact=False,
                      projected_crossflow_entrainment=False, crossflow_roughness_m=None,
                      relative_humidity=0., handoff_at_neutral_buoyancy=False,
                      thermal_lewis_number=1., couple_droplet_entrainment=False, radial_two_zone=False,
                      wall_section=None, edge_mixing=False, audit_entrainment=False,
                      arc_wind_roughness_m=None, entrainment_heating=False, initial_air_to_hydrogen_mass_ratio=0.,
                      hydrogen_enthalpy_fluid=None, entrainment_momentum=None, droplet_geometric_sigma=1.):
    """Integrate axial carrier mass and momentum with prescribed exit speed.

    Exit is assumed already pressure matched. A top-hat section admits air
    at coefficient times the relative speed. With projected crossflow, the
    rate is the larger of axial shear entrainment and wind intercepted by the
    projected jet width. Incoming air adds its ambient momentum.
    A saturated inlet can evaporate liquid with that air's sensible
    heat. Droplets and gas share a velocity until handoff. Alternatively,
    carried_liquid_kg_s adds an inert liquid mass and volume to a gas jet.
    With crossflow roughness, flight winds are referenced to the nozzle height
    and evaluated at the jet center or the exposed arc's mean height on ground.
    The thermal Lewis number scales the growth of the thermal footprint's
    radial variance at handoff, with the mass and momentum solution fixed.
    Entrainment heating converts the kinetic energy lost by mixing the jet
    and entrained air into sensible heat or latent heat in the same section.
    A dry, evolving vapor jet can start with a known mass of premixed air
    at the same inlet temperature and velocity as the hydrogen vapor.
    A dry jet may use ideal temperature-dependent hydrogen enthalpy.
    In an evolving evaporating jet the optional momentum scaling separates
    bulk-density effects from the ordinary geometric air intake.
    """
    start = np.asarray(start_xyz_m, dtype=float)
    direction = np.asarray(direction_xyz, dtype=float)
    air = np.asarray(ambient_velocity_xyz_m_s, dtype=float)
    if (type(thermal_lewis_number) not in (int, float)
            or not np.isfinite(thermal_lewis_number) or thermal_lewis_number <= 0.):
        raise ValueError("The jet thermal Lewis number must be finite and positive")
    if (any(vec.shape != (3,) or not np.isfinite(vec).all() for vec in (start, direction, air))
            or np.linalg.norm(direction) == 0):
        raise ValueError("Expected finite 3D jet vectors and a nonzero direction")
    if type(radial_two_zone) is not bool or (radial_two_zone and relative_humidity):
        raise ValueError("radial_two_zone requires a dry integral jet")
    if integral_buoyancy and weather_in_flight is None:
        raise ValueError("Integral jet buoyancy requires evolution in flight time")
    if record_sections and weather_in_flight is None:
        raise ValueError("Jet concentration sections require evolution in flight time")
    if crossflow_roughness_m is not None and (
            not np.isfinite(crossflow_roughness_m) or crossflow_roughness_m <= 0.
            or weather_in_flight is None or start[2] <= ground_z_m):
        raise ValueError("A logarithmic jet crossflow requires positive roughness, nozzle height and evolving wind")
    spatial_air = None
    if crossflow_blend_xy_m is not None:
        anchors = np.asarray(crossflow_blend_xy_m, dtype=float)
        if (weather_in_flight is None or anchors.shape != (2, 2) or not np.isfinite(anchors).all()
                or np.array_equal(anchors[0], anchors[1])):
            raise ValueError("Jet crossflow blending requires evolving weather and distinct horizontal anchor points")
        axis = anchors[1] - anchors[0]
        inverse_distance = axis / np.dot(axis, axis)

        def spatial_air(position, far_air):
            fraction = np.clip(np.dot(position[:2] - anchors[0], inverse_distance), 0., 1.)
            return (1. - fraction) * air + fraction * far_air
    if retain_ground_jet and not integral_buoyancy:
        raise ValueError("Retaining a ground jet requires integral buoyancy")
    if handoff_at_neutral_buoyancy and not retain_ground_jet:
        raise ValueError("Neutral buoyancy handoff requires a retained ground jet")
    if wall_section not in (None, "area", "area_and_entrainment") or (
            wall_section is not None and (not retain_ground_jet or finite_ground_contact or radial_two_zone)):
        raise ValueError("wall_section requires retained ground jet without early contact or radial zones")
    if type(edge_mixing) is not bool or (edge_mixing and (
            wall_section is None or relative_humidity or inlet_temperature_k > ambient_temperature_k)):
        raise ValueError("edge_mixing requires a dry, wall-bounded cold jet")
    if type(audit_entrainment) is not bool or (audit_entrainment and not record_sections):
        raise ValueError("Entrainment audit requires recorded flight sections")
    if type(entrainment_heating) is not bool:
        raise ValueError("entrainment_heating must be a Boolean")
    if arc_wind_roughness_m is not None and (
            not np.isfinite(arc_wind_roughness_m) or arc_wind_roughness_m <= 0.
            or weather_in_flight is None or wall_section != "area"
            or crossflow_roughness_m is not None or crossflow_blend_xy_m is not None
            or projected_crossflow_entrainment or couple_droplet_entrainment):
        raise ValueError("Arc wind intake requires area-conserving sections and an unmodified nozzle wind")
    if audit_entrainment and (crossflow_roughness_m is not None or crossflow_blend_xy_m is not None):
        raise ValueError("Entrainment audit currently uses the nozzle-referenced wind")
    if finite_ground_contact and not retain_ground_jet:
        raise ValueError("Finite-radius contact requires a retained ground jet")
    if (not np.isfinite(ground_drag_roughness_m) or ground_drag_roughness_m < 0.
            or (ground_drag_roughness_m and not retain_ground_jet)):
        raise ValueError("Jet ground drag requires a retained ground jet and nonnegative roughness")
    if not np.isfinite(ground_heat_w_m2_k) or ground_heat_w_m2_k < 0.:
        raise ValueError("Jet ground heat coefficient must be finite and nonnegative")
    ground_k = ambient_temperature_k if ground_temperature_k is None else ground_temperature_k
    if ground_heat_w_m2_k and (not retain_ground_jet or not np.isfinite(ground_k)
                               or not 0. < ground_k <= ambient_temperature_k
                               or inlet_temperature_k > ambient_temperature_k):
        raise ValueError("Jet ground heating requires a retained ground jet and a bounded ground temperature")
    ground_heat = (ground_heat_w_m2_k, ground_k) if ground_heat_w_m2_k else None
    positive = (hydrogen_kg_s, exit_speed_m_s, inlet_temperature_k,
                ambient_temperature_k, ambient_pressure_pa, path_limit_m)
    if (not np.isfinite([*positive, entrainment_coefficient, ground_z_m]).all()
            or min(positive) <= 0 or entrainment_coefficient < 0 or start[2] <= ground_z_m):
        raise ValueError("Invalid jet state or source at/below ground")
    sensible_table = None
    if hydrogen_enthalpy_fluid is not None:
        if (relative_humidity or radial_two_zone or edge_mixing
                or not 15. <= inlet_temperature_k <= ambient_temperature_k <= 600.):
            raise ValueError("Hydrogen sensible enthalpy requires a supported dry bulk jet section")
        sensible_table = hydrogen_sensible_table(hydrogen_enthalpy_fluid)
    rho_air = ambient_pressure_pa * M_AIR / (R * ambient_temperature_k)
    if not np.isfinite(relative_humidity) or not 0. <= relative_humidity <= 1.:
        raise ValueError("Jet humidity must be a fraction in [0,1]")
    moist_air = None
    if relative_humidity:
        if not 200. <= ambient_temperature_k <= 330. or inlet_temperature_k > ambient_temperature_k:
            raise ValueError("Moist jet requires cold hydrogen and an ambient temperature of 200–330 K")
        moist_air = JetMoistAir(ambient_temperature_k, ambient_pressure_pa, relative_humidity)
        rho_air = moist_air.density_kg_m3
    if not np.isfinite(initial_vapor_fraction) or not 0 <= initial_vapor_fraction <= 1:
        raise ValueError("Initial vapor fraction must be in [0,1]")
    two_phase = initial_vapor_fraction < 1.
    if entrainment_momentum not in (None, "bulk", "gas_bound") or (entrainment_momentum is not None and (
            weather_in_flight is None or relative_humidity or projected_crossflow_entrainment
            or arc_wind_roughness_m is not None or carried_liquid_kg_s)):
        raise ValueError("Momentum entrainment requires an evolving dry jet with axial intake")
    if (not np.isfinite(initial_air_to_hydrogen_mass_ratio)
            or initial_air_to_hydrogen_mass_ratio < 0.):
        raise ValueError("The initial air to hydrogen mass ratio must be finite and nonnegative")
    premixed_air = hydrogen_kg_s * initial_air_to_hydrogen_mass_ratio
    if premixed_air and (two_phase or carried_liquid_kg_s or relative_humidity or weather_in_flight is None):
        raise ValueError("Premixed air requires a dry evolving vapor jet")
    if two_phase and (latent_heat_j_kg is None or liquid_density_kg_m3 is None
                      or not np.isfinite([latent_heat_j_kg, liquid_density_kg_m3]).all()
                      or min(latent_heat_j_kg, liquid_density_kg_m3) <= 0
                      or ambient_temperature_k < inlet_temperature_k):
        raise ValueError("Two-phase jet requires saturated inlet, latent heat and liquid density")
    if (not np.isfinite(carried_liquid_kg_s) or carried_liquid_kg_s < 0
            or (carried_liquid_kg_s > 0 and
                (two_phase or liquid_density_kg_m3 is None
                 or not np.isfinite(liquid_density_kg_m3) or liquid_density_kg_m3 <= 0))):
        raise ValueError("Inert carried liquid requires a gas jet and positive liquid density")
    if couple_droplet_entrainment and interfacial_drop_diameter_m is None:
        raise ValueError("Coupled droplet entrainment requires finite-rate droplets")
    shrink_rate = None
    interfacial_exchange = None
    spectrum = None
    minimum_drop_ratio = 0.
    if droplet_geometric_sigma != 1.:
        if interfacial_drop_diameter_m is None or couple_droplet_entrainment:
            raise ValueError("A droplet spectrum requires finite-rate co-moving evaporation")
        spectrum = drop_mass_quadrature(droplet_geometric_sigma)
        minimum_drop_ratio = 1. - float(spectrum[0][-1])
    if interfacial_drop_diameter_m is not None:
        if (not np.isfinite(interfacial_drop_diameter_m) or interfacial_drop_diameter_m <= 0.
                or not two_phase or weather_in_flight is None):
            raise ValueError("Finite-rate evaporation requires a positive droplet diameter and a time-dependent two-phase jet")
        film_k = (ambient_temperature_k + inlet_temperature_k) / 2.
        viscosity = 1.716e-5 * (film_k / 273.15)**1.5 * (273.15 + 110.4) / (film_k + 110.4)
        conductivity = viscosity * CP_AIR / .71
        # Co-moving drops have no imposed slip convection (Nusselt number 2).
        scale = 8. * conductivity / (liquid_density_kg_m3 * latent_heat_j_kg * interfacial_drop_diameter_m**2)

        def shrink_rate(gas_k):
            return -scale * max(0., gas_k - inlet_temperature_k)
        if couple_droplet_entrainment:
            def interfacial_exchange(gas_k, ratio_sq, velocity, ambient, entrained, fraction, intake):
                return coupled_droplet_exchange(
                    gas_k, inlet_temperature_k, ambient_pressure_pa, interfacial_drop_diameter_m,
                    ratio_sq, liquid_density_kg_m3, latent_heat_j_kg, hydrogen_kg_s, fraction,
                    entrained, velocity, ambient, intake,
                )
    carrier_flow = hydrogen_kg_s + carried_liquid_kg_s
    carried_volume = carried_liquid_kg_s / liquid_density_kg_m3 if carried_liquid_kg_s else 0.
    momentum = (carrier_flow + premixed_air) * exit_speed_m_s * direction / np.linalg.norm(direction)
    if handoff_slip_ratio is not None and (
            not np.isfinite(handoff_slip_ratio) or handoff_slip_ratio <= 0):
        raise ValueError("The jet handoff slip ratio must be finite and positive")
    ambient_speed = np.linalg.norm(air)
    reference_slip = np.linalg.norm(momentum / (carrier_flow + premixed_air) - air)
    slip_target = 0. if handoff_slip_ratio is None else handoff_slip_ratio * ambient_speed

    def constant_air_mixing_heat(entrained):
        return .5 * carrier_flow * entrained / (carrier_flow + entrained) * reference_slip**2

    def flight_mixing_heat(state):
        return max(0., state[8 + int(shrink_rate is not None) + int(ground_heat is not None)])

    def section(entrained, momentum_xyz, diameter_ratio_sq=None, heat_power_w=0.):
        # Embedded Runge–Kutta stages can temporarily step below the inlet
        # mass even though all accepted entrainment increments are positive.
        entrained = max(entrained, premixed_air)
        mass = carrier_flow + entrained
        speed = float(np.linalg.norm(momentum_xyz) / mass)
        if speed <= 1e-8:
            raise ValueError("Jet stalled before handoff")
        heat_capacity = hydrogen_kg_s * CP_H2 + entrained * CP_AIR
        if entrainment_heating and weather_in_flight is None:
            heat_power_w += constant_air_mixing_heat(entrained)
        if moist_air is None:
            heat_supply = (entrained - premixed_air) * CP_AIR * (ambient_temperature_k - inlet_temperature_k) + heat_power_w
        else:
            _, inlet_air_deficit, _ = moist_air.state(inlet_temperature_k, entrained, hydrogen_kg_s,
                                                       inlet_temperature_k < TRIPLE_K)
            heat_supply = inlet_air_deficit + heat_power_w
        vapor_fraction = 1.
        evaporation = 0.
        liquid_volume_rate = carried_volume
        if two_phase:
            if spectrum is not None and diameter_ratio_sq is not None:
                evaporated_fraction = polydisperse_evaporated_fraction(diameter_ratio_sq, *spectrum)
            else:
                evaporated_fraction = (1. if diameter_ratio_sq is None else
                                       1. - min(1., max(diameter_ratio_sq, 0.))**1.5)
            evaporation = min(heat_supply, hydrogen_kg_s * (1 - initial_vapor_fraction)
                              * latent_heat_j_kg * evaporated_fraction)
            vapor_fraction = min(1., initial_vapor_fraction + evaporation / (hydrogen_kg_s * latent_heat_j_kg))
            liquid_volume_rate = hydrogen_kg_s * (1 - vapor_fraction) / liquid_density_kg_m3
            if diameter_ratio_sq is not None:
                heat_capacity = vapor_fraction * hydrogen_kg_s * CP_H2 + entrained * CP_AIR
        if moist_air is not None:
            temperature, molar_flow, deficit, condensate = moist_air.mix(
                inlet_temperature_k, entrained, vapor_fraction * hydrogen_kg_s, heat_power_w, evaporation,
            )
            volume_rate = molar_flow * R * temperature / ambient_pressure_pa + liquid_volume_rate
            radius = np.sqrt(volume_rate / (pi * speed))
            return speed, temperature, radius, momentum_xyz / mass, vapor_fraction, evaporation, (
                molar_flow, deficit, condensate,
            )
        temperature = inlet_temperature_k
        if sensible_table is not None:
            temperature = dry_jet_sensible_temperature(
                sensible_table, inlet_temperature_k, vapor_fraction * hydrogen_kg_s,
                entrained * CP_AIR, heat_supply - evaporation,
            )
        elif heat_capacity > 0.:
            temperature += (heat_supply - evaporation) / heat_capacity
        molar_flow = vapor_fraction * hydrogen_kg_s / M_H2 + entrained / M_AIR
        volume_rate = molar_flow * R * temperature / ambient_pressure_pa + liquid_volume_rate
        radius = np.sqrt(volume_rate / (pi * speed))
        return speed, temperature, radius, momentum_xyz / mass, vapor_fraction, evaporation, None

    def derivative(_, state):
        _, _, radius, velocity, *_ = section(max(state[3], 0.), state[4:])
        speed = np.linalg.norm(velocity)
        if projected_crossflow_entrainment:
            entrained_per_m = _projected_entrainment_per_length(velocity, air, radius, rho_air,
                                                              entrainment_coefficient)
        else:
            entrained_per_m = 2 * pi * radius * rho_air * entrainment_coefficient * np.linalg.norm(velocity - air)
        return np.concatenate((velocity / speed, [entrained_per_m], air * entrained_per_m))

    def ground(_, state):
        clearance = state[2] - ground_z_m
        if not finite_ground_contact:
            return clearance
        ratio = state[8] if shrink_rate is not None else None
        ground_power = (max(0., state[8 + int(shrink_rate is not None)])
                        if entrainment_heating and ground_heat is not None else 0.)
        mixing_power = flight_mixing_heat(state) if entrainment_heating else 0.
        speed, _, radius, velocity, *_ = section(max(state[3], 0.), state[4:7], ratio, ground_power + mixing_power)
        # The section is normal to the centerline, so its vertical reach
        # is the local radius multiplied by the horizontal direction cosine.
        return clearance - radius * np.linalg.norm(velocity[:2]) / speed

    ground.terminal = True
    ground.direction = -1

    def matched(_, state):
        mass = carrier_flow + state[3]
        slip_margin = carrier_flow * reference_slip / mass - slip_target
        # A head-on opposing wind can bring axial speed to zero first.
        speed_margin = np.linalg.norm(state[4:]) / mass - 1e-6
        return min(slip_margin, speed_margin)

    matched.terminal = True
    matched.direction = -1
    initial = np.concatenate((start, [premixed_air], momentum))
    travel_time = 0.
    final_drop_ratio = None
    ground_attached = False
    ground_heat_power_w = 0.
    ground_drag_force_n = 0.
    ground_contact_xyz_m = None
    entrainment_heat_w = None
    profile = [] if record_sections else None
    if weather_in_flight is not None:
        weather_in_flight = list(weather_in_flight)
        ends = np.asarray([end for end, _ in weather_in_flight])
        if (not len(ends) or not np.isfinite(ends).all() or ends[0] <= 0.
                or np.any(np.diff(ends) <= 0.) or not np.isfinite(departure_s)
                or not 0. <= departure_s < ends[-1]
                or any(np.shape(wind) != (3,) or not np.isfinite(wind).all() for _, wind in weather_in_flight)):
            raise ValueError("Jet flight weather must cover departure and have increasing ends and finite winds")
        flight = _follow_weather(
            initial, carrier_flow, section, ground, path_limit_m, handoff_slip_ratio,
            rho_air, entrainment_coefficient, departure_s, weather_in_flight, shrink_rate, integral_buoyancy,
            retain_ground_jet, ground_z_m, ground_heat, profile, spatial_air, ground_drag_roughness_m,
            projected_crossflow_entrainment, crossflow_roughness_m, handoff_at_neutral_buoyancy, interfacial_exchange,
            wall_section, arc_wind_roughness_m, entrainment_heating, entrainment_momentum, minimum_drop_ratio,
        )
        (path, centerline, final, reason, travel_time, final_drop_ratio, ground_attached,
         ground_heat_power_w, ground_drag_force_n, ground_contact_xyz_m, entrainment_heat_w) = flight
        hit = reason == "ground_impact"
    elif slip_target > 0. and reference_slip <= slip_target:
        path, centerline, final, hit, reason = 0., initial[None, :3], initial, False, "crossflow"
    else:
        events = (ground, matched) if slip_target > 0. else ground
        solution = solve_ivp(
            derivative, (0., path_limit_m), initial,
            events=events, max_step=path_limit_m / 20, rtol=1e-7, atol=1e-9,
            dense_output=compute_travel_time,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        path, centerline, final = float(solution.t[-1]), solution.y[:3].T, solution.y[:, -1]
        hit = bool(solution.t_events[0].size)
        reason = "ground_impact" if hit else "path_limit"
        if hit:
            ground_contact_xyz_m = tuple(map(float, final[:3]))
        if not hit and slip_target > 0. and solution.t_events[1].size:
            reason = "crossflow"
        if compute_travel_time:
            halfwidth = np.diff(solution.t) / 2.
            midpoint = (solution.t[1:] + solution.t[:-1]) / 2.
            nodes = np.sqrt(3. / 5.) * np.array([-1., 0., 1.])
            weights = np.array([5., 8., 5.]) / 9.
            sample_points = midpoint[:, None] + halfwidth[:, None] * nodes
            state = solution.sol(sample_points.ravel())
            inverse_speed = (carrier_flow + state[3]) / np.linalg.norm(state[4:], axis=0)
            travel_time = float(np.dot(halfwidth, inverse_speed.reshape(-1, 3) @ weights))
    accumulated_heat = ground_heat_power_w + (entrainment_heat_w or 0.)
    if entrainment_heating and weather_in_flight is None:
        entrainment_heat_w = constant_air_mixing_heat(final[3])
    speed, temperature, radius, velocity, vapor_fraction, evaporation, moist_end = section(
        final[3], final[4:], final_drop_ratio, accumulated_heat,
    )
    thermal_radius = None
    if thermal_lewis_number != 1.:
        exit_radius = section(0., momentum, 1. if shrink_rate is not None else None)[2]
        # For the same profile shape the radial variance is proportional to
        # radius squared. Scale only variance gained since the nozzle exit.
        growth = max(0., radius**2 - exit_radius**2)
        thermal_radius = sqrt(min(radius, exit_radius)**2 + thermal_lewis_number * growth)
        if not np.isfinite(thermal_radius):
            raise ValueError("The jet thermal footprint is too large")
    position = final[:3].copy()
    if hit:
        position[2] = ground_z_m
    def radial_zones(fraction, entrained, local_temperature):
        if not radial_two_zone:
            return None
        vapor_rate = hydrogen_kg_s * fraction
        liquid_rate = hydrogen_kg_s - vapor_rate + carried_liquid_kg_s
        liquid_volume = max(0., liquid_rate) / liquid_density_kg_m3 if liquid_rate > 0. else 0.
        return reconstruct_radial_zones(vapor_rate, liquid_volume, entrained, local_temperature,
                                        inlet_temperature_k, ambient_temperature_k, ambient_pressure_pa)

    def scalar_edge(radius, height, projection, fraction, entrained, temperature, attached):
        # Use an expanded support for the parabola so full and half disks
        # preserve the uniform footprint's radial second moment.
        radius *= PARABOLIC_SUPPORT_SCALE
        gap = max(0., height - ground_z_m) / projection if projection > 0. else np.inf
        support = sqrt(2.) * radius if attached else wall_radius(radius, gap)
        edge = reconstruct_edge(hydrogen_kg_s * fraction, entrained, ambient_temperature_k,
                                inlet_temperature_k, temperature, gap / support)
        return support, edge

    sections = []
    air_totals = np.zeros(3) if audit_entrainment else None
    previous_entrained = premixed_air
    previous_partition = None
    previous_attachment = False
    for age, state, attached, section_air in profile or ():
        entrained = max(0., state[3])
        ratio = state[8] if shrink_rate is not None else None
        heat = max(0., state[8 + int(shrink_rate is not None)]) if ground_heat is not None else 0.
        if entrainment_heating:
            heat += flight_mixing_heat(state)
        local_speed, local_temperature, local_radius, local_velocity, fraction, local_evaporation, moist_state = section(
            entrained, state[4:7], ratio, heat,
        )
        probe_radius = float(local_radius) * (np.sqrt(2.) if attached else 1.)
        if wall_section is not None and not attached:
            projection = np.linalg.norm(local_velocity[:2]) / local_speed
            if projection > 0.:
                probe_radius = wall_radius(local_radius, (state[2] - ground_z_m) / projection)
        edge = None
        if edge_mixing:
            probe_radius, edge = scalar_edge(local_radius, state[2], np.linalg.norm(local_velocity[:2]) / local_speed,
                                             fraction, entrained, local_temperature, attached)
        hydrogen_moles = hydrogen_kg_s * fraction / M_H2
        total_moles = hydrogen_moles + entrained / M_AIR if moist_state is None else moist_state[0]
        volpct = 100. * hydrogen_moles / total_moles if total_moles > 0. else 0.
        budget = None
        if audit_entrainment:
            projection = np.linalg.norm(local_velocity[:2]) / local_speed
            clearance = state[2] - ground_z_m
            if arc_wind_roughness_m is None:
                partition = audit_uniform_arc(
                    local_radius * (sqrt(2.) if attached else 1.), clearance, projection, attached,
                    wall_section == "area_and_entrainment" and not attached,
                )
            else:
                arc, _ = log_wind_arc_exchange(local_radius, clearance, projection, local_velocity, section_air,
                                                arc_wind_roughness_m, start[2] - ground_z_m)
                partition = np.r_[arc / arc.sum(), 0.] if arc.sum() > 0. else np.array((0., 1., 0.))
            midpoint = ((previous_partition + partition) * .5
                        if previous_partition is not None and previous_attachment == attached else partition)
            air_totals += (entrained - previous_entrained) * midpoint
            previous_entrained, previous_partition, previous_attachment = entrained, partition, attached
            initial_gas = hydrogen_kg_s * (initial_vapor_fraction if two_phase else 1.)
            budget = JetMixingBudget(*map(float, air_totals), initial_gas,
                                    max(0., hydrogen_kg_s * fraction - initial_gas),
                                    hydrogen_kg_s * (1. - fraction) + carried_liquid_kg_s, local_evaporation)
        sections.append(JetSection(tuple(map(float, state[:3])), age,
                                   probe_radius,
                                   float(volpct), float(local_temperature), float(fraction), float(entrained),
                                   radial_zones(fraction, entrained, local_temperature), edge, budget))
    cold_shape = None
    if edge_mixing:
        _, edge = scalar_edge(thermal_radius or radius, position[2], np.linalg.norm(velocity[:2]) / speed,
                              vapor_fraction, final[3], temperature, ground_attached)
        cold_shape = edge.cold_shape_fraction
    sensible_deficit = None
    if sensible_table is not None:
        temperatures, enthalpies = sensible_table
        ambient_h, section_h = np.interp((ambient_temperature_k, temperature), temperatures, enthalpies)
        sensible_deficit = float(vapor_fraction * hydrogen_kg_s * (ambient_h - section_h)
                                 + final[3] * CP_AIR * (ambient_temperature_k - temperature))
    return JetHandoff(
        position_xyz_m=tuple(map(float, position)),
        direction_xyz=tuple(map(float, velocity / speed)),
        speed_m_s=speed, radius_m=float(radius), entrained_air_kg_s=float(final[3]),
        hydrogen_kg_s=float(hydrogen_kg_s), temperature_k=float(temperature),
        vapor_mass_fraction=float(vapor_fraction),
        air_enthalpy_deficit_w=float(final[3] * CP_AIR * (ambient_temperature_k - temperature)
                                     if moist_end is None else moist_end[1]),
        evaporation_power_w=float(evaporation),
        path_m=path, ground_impact=hit,
        centerline_xyz_m=tuple(tuple(map(float, point)) for point in centerline),
        handoff_reason=reason,
        travel_time_s=travel_time,
        carried_liquid_kg_s=float(carried_liquid_kg_s),
        ground_attached=ground_attached,
        ground_heat_power_w=ground_heat_power_w,
        sections=tuple(sections),
        ground_drag_force_n=ground_drag_force_n,
        ground_contact_xyz_m=ground_contact_xyz_m,
        condensed_water_kg_s=0. if moist_end is None else float(moist_end[2]),
        moist_air_enthalpy_deficit_w=None if moist_end is None else float(moist_end[1]),
        thermal_radius_m=thermal_radius,
        entrainment_heat_w=entrainment_heat_w,
        wall_section_ground_z_m=ground_z_m if wall_section is not None else None,
        edge_cold_shape_fraction=cold_shape,
        radial_zones=radial_zones(vapor_fraction, final[3], temperature),
        dry_sensible_deficit_w=sensible_deficit,
    )


def check_clear_centerline(handoff, boxes):
    """Reject a modeled centerline reaching a building interior."""
    points = np.asarray(handoff.centerline_xyz_m)
    for x, y, length, width, height in boxes:
        low, high = np.array([x, y, 0.]), np.array([x + length, y + width, height])
        for start, end in zip(points[:-1], points[1:], strict=True):
            delta = end - start
            stationary = delta == 0
            outside = (start <= low) | (start >= high)
            if handoff.ground_attached and start[2] == low[2]:
                outside[2] = False
            if np.any(stationary & outside):
                continue
            moving = ~stationary
            distances = np.stack(((low[moving] - start[moving]) / delta[moving],
                                  (high[moving] - start[moving]) / delta[moving]))
            enter = max(0., float(np.min(distances, axis=0).max(initial=-np.inf)))
            leave = min(1., float(np.max(distances, axis=0).min(initial=np.inf)))
            if enter < leave:
                raise ValueError("Jet centerline intersects a building before handoff")


def _linear_source_deposition(grid, solid, points, weights):
    """Distribute area samples to neighboring fluid cell centers."""
    coordinates = points / grid.spacing_m - .5
    base = np.floor(coordinates).astype(int)
    fraction = coordinates - base
    offsets = np.indices((2, 2, 2)).reshape(3, -1).T
    neighbors = np.clip(base[:, None, :] + offsets, 0, np.asarray(grid.cells) - 1)
    relative = np.prod(np.where(offsets, fraction[:, None, :], 1. - fraction[:, None, :]), axis=-1)
    relative[solid[tuple(np.moveaxis(neighbors[..., ::-1], -1, 0))]] = 0.
    # The original sample is in a fluid cell, so at least its containing
    # cell contributes. Renormalize only the weights of this sample.
    samples = weights[:, None] * relative / relative.sum(axis=1, keepdims=True)
    active = samples > 0.
    return neighbors[active], samples[active]


def ground_sector_footprint(grid, solid, origin, offsets, weights, deposition):
    """Map weighted sector endpoints to fluid cells in the first layer."""
    points = np.column_stack((np.asarray(origin[:2]) + offsets,
                              np.full(len(offsets), grid.spacing_m[2] / 2.)))
    indices = np.floor(points / grid.spacing_m).astype(int)
    keep = np.all((indices >= 0) & (indices < grid.cells), axis=1)
    keep[keep] = ~solid[tuple(indices[keep, ::-1].T)]
    dropped = float(weights[~keep].sum())
    if not keep.any():
        return (), dropped
    if deposition == "linear":
        indices, amounts = _linear_source_deposition(grid, solid, points[keep], weights[keep])
    elif deposition == "cell":
        indices, amounts = indices[keep], weights[keep]
    else:
        raise ValueError("Invalid sector footprint deposition")
    cells, groups = np.unique(indices, axis=0, return_inverse=True)
    mass = np.bincount(groups, weights=amounts)
    return tuple((tuple(map(int, cell)), float(weight / mass.sum()))
                 for cell, weight in zip(cells, mass, strict=True)), dropped


def source_footprint(grid, solid, handoff, *, radial_samples=8, angular_samples=32,
                     flux_profile="uniform", deposition="cell", inner_radius_fraction=0.,
                     ground_aspect_ratio=1., ground_preserve_height=False,
                     ground_lateral_profile="uniform"):
    """Map a circular section into finite-volume source weights.

    Midpoints in radius-squared and angle receive equal area weight. The
    parabolic profile weights those areas by their relative hydrogen flux.
    Blocked or outside points are excluded and their area share is reported.
    A non-unit ground aspect ratio stretches an attached jet across the
    ground and compresses it vertically by inverse factors at equal area.
    Preserving the height instead leaves the original vertical support in
    place and spreads the same source flux over a larger area.
    The wall_layer profile tapers this lateral stretch to zero by the
    elevation where the reference half-circle's chord is half its base.
    """
    if (not all(isinstance(n, (int, np.integer)) for n in (radial_samples, angular_samples))
            or min(radial_samples, angular_samples) < 1 or solid.shape != grid.cells[::-1]):
        raise ValueError("Invalid jet footprint settings")
    if flux_profile not in ("uniform", "parabolic") or deposition not in ("cell", "linear"):
        raise ValueError("Invalid jet footprint profile or deposition")
    if (not isinstance(ground_aspect_ratio, (int, float)) or isinstance(ground_aspect_ratio, bool)
            or not np.isfinite(ground_aspect_ratio) or ground_aspect_ratio < 1.):
        raise ValueError("Ground handoff aspect ratio must be a finite number of at least one")
    if type(ground_preserve_height) is not bool:
        raise ValueError("Ground handoff height preservation must be a Boolean")
    if ground_lateral_profile not in ("uniform", "wall_layer"):
        raise ValueError("Invalid ground lateral footprint profile")
    if ground_lateral_profile == "wall_layer" and not ground_preserve_height:
        raise ValueError("The wall-layer footprint requires preserving the original height")
    position = np.asarray(handoff.position_xyz_m)
    direction = np.asarray(handoff.direction_xyz)
    tangent = np.cross(direction, np.eye(3)[np.argmin(np.abs(direction))])
    tangent /= np.linalg.norm(tangent)
    second = np.cross(direction, tangent)
    if not 0. <= inner_radius_fraction < 1.:
        raise ValueError("Invalid inner radius for jet footprint")
    area_fraction = (np.arange(radial_samples) + 0.5) / radial_samples
    if inner_radius_fraction:
        inner_area = inner_radius_fraction**2
        area_fraction = inner_area + (1. - inner_area) * area_fraction
    support_radius = handoff.radius_m
    wall = handoff.wall_section_ground_z_m
    if wall is not None and not handoff.ground_attached and not handoff.ground_impact:
        projection = np.linalg.norm(direction[:2])
        if projection > 0.:
            support_radius = wall_radius(support_radius, (position[2] - wall) / projection)
    radii = support_radius * np.sqrt(area_fraction)
    angles = (np.arange(angular_samples) + 0.5) * (2 * pi / angular_samples)
    offsets = (np.cos(angles)[:, None] * tangent + np.sin(angles)[:, None] * second)
    points = position + (radii[:, None, None] * offsets[None, ...]).reshape(-1, 3)
    if handoff.ground_attached:
        points = position + np.sqrt(2.) * (points - position)
        points[:, 2] = position[2] + np.abs(points[:, 2] - position[2])
        if ground_aspect_ratio != 1.:
            horizontal = direction[:2]
            magnitude = np.linalg.norm(horizontal)
            if magnitude == 0. or abs(direction[2]) > 1.e-10:
                raise ValueError("An attached elliptical footprint requires a horizontal jet")
            cross = np.array([-horizontal[1], horizontal[0]]) / magnitude
            factor = np.sqrt(ground_aspect_ratio)
            lateral = (points[:, :2] - position[:2]) @ cross
            width_increase = factor - 1.
            if ground_lateral_profile == "wall_layer" and support_radius > 0.:
                half_chord_height = np.sqrt(1.5) * support_radius
                remaining = np.clip(1. - (points[:, 2] - position[2]) / half_chord_height, 0., 1.)
                width_increase *= remaining**2 * (3. - 2. * remaining)
            points[:, :2] += (width_increase * lateral)[:, None] * cross
            if not ground_preserve_height:
                points[:, 2] = position[2] + (points[:, 2] - position[2]) / factor
    elif handoff.ground_impact:
        # On impact, distribute the gas in the first fluid layer horizontally.
        points[:, :2] = position[:2] + (radii[:, None, None] *
                    np.stack((np.cos(angles), np.sin(angles)), axis=1)[None, ...]).reshape(-1, 2)
        points[:, 2] = grid.spacing_m[2] / 2
    indices = np.floor(points / grid.spacing_m).astype(int)
    keep = np.all((indices >= 0) & (indices < grid.cells), axis=1)
    if wall is not None:
        keep &= points[:, 2] >= wall
    inside = np.flatnonzero(keep)
    keep[inside] = ~solid[tuple(indices[inside, ::-1].T)]
    survivors = int(keep.sum())
    if not survivors:
        raise ValueError("Jet handoff footprint contains no fluid samples")
    if flux_profile == "uniform" and deposition == "cell":
        cells, mass = np.unique(indices[keep], axis=0, return_counts=True)
    else:
        weights = np.ones(survivors)
        if flux_profile == "parabolic":
            weights = np.repeat(1. - area_fraction, angular_samples)[keep]
        fluid_cells, contributions = (_linear_source_deposition(grid, solid, points[keep], weights)
                                      if deposition == "linear" else (indices[keep], weights))
        cells, groups = np.unique(fluid_cells, axis=0, return_inverse=True)
        mass = np.bincount(groups, weights=contributions)
    total = mass.sum()
    return tuple((tuple(map(int, cell)), float(amount / total))
                 for cell, amount in zip(cells, mass, strict=True)), 1 - survivors / len(points)
