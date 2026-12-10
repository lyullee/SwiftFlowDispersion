"""Pressure-matched integral jet with ambient-air entrainment."""

from dataclasses import dataclass
from math import log1p, pi

import numpy as np
from scipy.integrate import solve_ivp

from .moisture import CP_AIR, CP_H2, M_AIR, M_H2, R, TRIPLE_K, JetMoistAir


@dataclass(frozen=True)
class JetSection:
    xyz_m: tuple[float, float, float]
    flight_s: float
    radius_m: float
    hydrogen_volpct: float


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
                    handoff_at_neutral_buoyancy):
    """Integrate in flight time, with exact breaks at changes of ambient wind."""
    state = np.r_[initial, 0.]
    if drop_shrink_coefficient is not None:
        state = np.r_[state, 1.]
    heat_index = len(state)
    if ground_heat is not None:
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
        heat = max(0., current[heat_index]) if ground_heat is not None else 0.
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
                heat_power = max(0., current[heat_index]) if ground_heat is not None else 0.
                radius = section(max(current[3], 0.), current[4:7], diameter_ratio_sq, heat_power)[2]
            local = crossflow(current, radius)
            target = 0. if slip_ratio is None else slip_ratio * np.linalg.norm(local)
            return min(np.linalg.norm(velocity - local) - target, np.linalg.norm(velocity) - 1e-6)

        margin.terminal = True
        margin.direction = -1
        def derivative(_, current):
            diameter_ratio_sq = current[8] if drop_shrink_coefficient is not None else None
            heat_power = max(0., current[heat_index]) if ground_heat is not None else 0.
            speed, gas_k, radius, velocity, *_ = section(
                max(current[3], 0.), current[4:7], diameter_ratio_sq, heat_power,
            )
            local = crossflow(current, radius)
            if projected_crossflow_entrainment:
                entrained_rate = speed * _projected_entrainment_per_length(
                    velocity, local, radius, rho_air, entrainment_coefficient,
                )
            else:
                entrained_rate = (2 * pi * radius * rho_air * entrainment_coefficient
                                  * np.linalg.norm(velocity - local) * speed)
            if attached:
                # A semicircle of the same cross-sectional area has less free perimeter.
                entrained_rate /= np.sqrt(2.)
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
                rates = np.r_[rates, drop_shrink_coefficient(gas_k) if diameter_ratio_sq > 0. else 0.]
            if ground_heat is not None:
                coefficient, ground_k = ground_heat
                contact_width = 2. * np.sqrt(2.) * radius
                heat_rate = coefficient * contact_width * max(0., ground_k - gas_k) * speed if attached else 0.
                rates = np.r_[rates, heat_rate]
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
                profile.extend((float(time - departure_s), current.copy(), attached)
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
    final_drag = max(0., float(state[-1])) if ground_drag_roughness_m else 0.
    return (float(state[7]), np.asarray(centerline), state[:7], reason, now - departure_s,
            final_ratio, attached, final_heat, final_drag, contact)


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
                      relative_humidity=0., handoff_at_neutral_buoyancy=False):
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
    """
    start = np.asarray(start_xyz_m, dtype=float)
    direction = np.asarray(direction_xyz, dtype=float)
    air = np.asarray(ambient_velocity_xyz_m_s, dtype=float)
    if (any(vec.shape != (3,) or not np.isfinite(vec).all() for vec in (start, direction, air))
            or np.linalg.norm(direction) == 0):
        raise ValueError("Expected finite 3D jet vectors and a nonzero direction")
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
    shrink_rate = None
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
    carrier_flow = hydrogen_kg_s + carried_liquid_kg_s
    carried_volume = carried_liquid_kg_s / liquid_density_kg_m3 if carried_liquid_kg_s else 0.
    momentum = carrier_flow * exit_speed_m_s * direction / np.linalg.norm(direction)
    if handoff_slip_ratio is not None and (
            not np.isfinite(handoff_slip_ratio) or handoff_slip_ratio <= 0):
        raise ValueError("The jet handoff slip ratio must be finite and positive")
    ambient_speed = np.linalg.norm(air)
    reference_slip = np.linalg.norm(momentum / carrier_flow - air)
    slip_target = 0. if handoff_slip_ratio is None else handoff_slip_ratio * ambient_speed

    def section(entrained, momentum_xyz, diameter_ratio_sq=None, heat_power_w=0.):
        mass = carrier_flow + entrained
        speed = float(np.linalg.norm(momentum_xyz) / mass)
        if speed <= 1e-8:
            raise ValueError("Jet stalled before handoff")
        heat_capacity = hydrogen_kg_s * CP_H2 + entrained * CP_AIR
        if moist_air is None:
            heat_supply = entrained * CP_AIR * (ambient_temperature_k - inlet_temperature_k) + heat_power_w
        else:
            _, inlet_air_deficit, _ = moist_air.state(inlet_temperature_k, entrained, hydrogen_kg_s,
                                                       inlet_temperature_k < TRIPLE_K)
            heat_supply = inlet_air_deficit + heat_power_w
        vapor_fraction = 1.
        evaporation = 0.
        liquid_volume_rate = carried_volume
        if two_phase:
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
        if heat_capacity > 0.:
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
        speed, _, radius, velocity, *_ = section(max(state[3], 0.), state[4:7], ratio)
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
    initial = np.concatenate((start, [0.], momentum))
    travel_time = 0.
    final_drop_ratio = None
    ground_attached = False
    ground_heat_power_w = 0.
    ground_drag_force_n = 0.
    ground_contact_xyz_m = None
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
            projected_crossflow_entrainment, crossflow_roughness_m, handoff_at_neutral_buoyancy,
        )
        (path, centerline, final, reason, travel_time, final_drop_ratio, ground_attached,
         ground_heat_power_w, ground_drag_force_n, ground_contact_xyz_m) = flight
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
    speed, temperature, radius, velocity, vapor_fraction, evaporation, moist_end = section(
        final[3], final[4:], final_drop_ratio, ground_heat_power_w,
    )
    position = final[:3].copy()
    if hit:
        position[2] = ground_z_m
    sections = []
    for age, state, attached in profile or ():
        entrained = max(0., state[3])
        ratio = state[8] if shrink_rate is not None else None
        heat = max(0., state[8 + int(shrink_rate is not None)]) if ground_heat is not None else 0.
        _, _, local_radius, _, fraction, _, moist_state = section(entrained, state[4:7], ratio, heat)
        hydrogen_moles = hydrogen_kg_s * fraction / M_H2
        total_moles = hydrogen_moles + entrained / M_AIR if moist_state is None else moist_state[0]
        volpct = 100. * hydrogen_moles / total_moles if total_moles > 0. else 0.
        sections.append(JetSection(tuple(map(float, state[:3])), age,
                                   float(local_radius) * (np.sqrt(2.) if attached else 1.),
                                   float(volpct)))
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


def source_footprint(grid, solid, handoff, *, radial_samples=8, angular_samples=32,
                     flux_profile="uniform", deposition="cell"):
    """Map a circular section into finite-volume source weights.

    Midpoints in radius-squared and angle receive equal area weight. The
    parabolic profile weights those areas by their relative hydrogen flux.
    Blocked or outside points are excluded and their area share is reported.
    """
    if radial_samples < 1 or angular_samples < 1 or solid.shape != grid.cells[::-1]:
        raise ValueError("Invalid jet footprint settings")
    if flux_profile not in ("uniform", "parabolic") or deposition not in ("cell", "linear"):
        raise ValueError("Invalid jet footprint profile or deposition")
    position = np.asarray(handoff.position_xyz_m)
    direction = np.asarray(handoff.direction_xyz)
    tangent = np.cross(direction, np.eye(3)[np.argmin(np.abs(direction))])
    tangent /= np.linalg.norm(tangent)
    second = np.cross(direction, tangent)
    radii = handoff.radius_m * np.sqrt((np.arange(radial_samples) + 0.5) / radial_samples)
    angles = (np.arange(angular_samples) + 0.5) * (2 * pi / angular_samples)
    offsets = (np.cos(angles)[:, None] * tangent + np.sin(angles)[:, None] * second)
    points = position + (radii[:, None, None] * offsets[None, ...]).reshape(-1, 3)
    if handoff.ground_attached:
        points = position + np.sqrt(2.) * (points - position)
        points[:, 2] = position[2] + np.abs(points[:, 2] - position[2])
    elif handoff.ground_impact:
        # On impact, distribute the gas in the first fluid layer horizontally.
        points[:, :2] = position[:2] + (radii[:, None, None] *
                    np.stack((np.cos(angles), np.sin(angles)), axis=1)[None, ...]).reshape(-1, 2)
        points[:, 2] = grid.spacing_m[2] / 2
    indices = np.floor(points / grid.spacing_m).astype(int)
    keep = np.all((indices >= 0) & (indices < grid.cells), axis=1)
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
            radial_fraction_squared = (np.arange(radial_samples) + .5) / radial_samples
            weights = np.repeat(1. - radial_fraction_squared, angular_samples)[keep]
        fluid_cells, contributions = (_linear_source_deposition(grid, solid, points[keep], weights)
                                      if deposition == "linear" else (indices[keep], weights))
        cells, groups = np.unique(fluid_cells, axis=0, return_inverse=True)
        mass = np.bincount(groups, weights=contributions)
    total = mass.sum()
    return tuple((tuple(map(int, cell)), float(amount / total))
                 for cell, amount in zip(cells, mass, strict=True)), 1 - survivors / len(points)
