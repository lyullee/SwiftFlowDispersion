"""Steady axisymmetric jet benchmark with prescribed positive axial coflow."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded


@dataclass(frozen=True)
class RoundJetProfiles:
    axial_m: np.ndarray
    radius_m: np.ndarray
    axial_velocity_m_s: np.ndarray
    species_mass_fraction: np.ndarray
    annular_mass_flow_kg_s: np.ndarray
    integrated_buoyancy_n: np.ndarray


def _march_diffusion(values, conductance, mass_flow, step):
    """Implicit annular flux exchange with zero flux on both boundaries."""
    outward = step * conductance / mass_flow[:-1]
    inward = step * conductance / mass_flow[1:]
    matrix = np.zeros((3, len(values)))
    matrix[0, 1:] = -outward
    matrix[1] = 1.
    matrix[1, :-1] += outward
    matrix[1, 1:] += inward
    matrix[2, :-1] = -inward
    return solve_banded((1, 1), matrix, values, check_finite=False)


def march_round_jet(axial_m, radial_edges_m, inlet_velocity_m_s, inlet_mass_fraction, *,
                    coflow_m_s, species_density_kg_m3, ambient_density_kg_m3,
                    viscosity_m2_s, diffusivity_m2_s, maximum_step_m,
                    eddy_coefficient=.028, turbulent_schmidt=.7, development_slope=None,
                    axial_gravity_m_s2=0., taper_eddy_at_edge=False):
    """March momentum and species in the cumulative axial mass-flow coordinate.

    Streamtube annuli expand consistently with local density and axial velocity.
    Supports pressure-matched jets with negligible axial diffusion, pressure
    gradient beyond ambient hydrostatic pressure. The outer boundary follows
    a surrounding streamline. Positive axial gravity denotes upward flow.
    An optional development slope caps the eddy length by distance from the inlet.
    """
    stations = np.asarray(axial_m, dtype=float)
    edges = np.asarray(radial_edges_m, dtype=float)
    velocity = np.asarray(inlet_velocity_m_s, dtype=float)
    fraction = np.asarray(inlet_mass_fraction, dtype=float)
    constants = (coflow_m_s, species_density_kg_m3, ambient_density_kg_m3,
                 viscosity_m2_s, diffusivity_m2_s, maximum_step_m,
                 eddy_coefficient, turbulent_schmidt, axial_gravity_m_s2)
    if development_slope is not None and (not np.isfinite(development_slope) or development_slope <= 0.):
        raise ValueError("Expected a positive eddy length development slope")
    if (stations.ndim != 1 or not stations.size or stations[0] < 0.
            or np.any(np.diff(stations) <= 0.)
            or edges.ndim != 1 or len(edges) < 3 or edges[0] != 0. or np.any(np.diff(edges) <= 0.)
            or velocity.shape != (len(edges) - 1,) or fraction.shape != velocity.shape
            or np.any(velocity <= 0.) or np.any((fraction < 0.) | (fraction > 1.))
            or not all(np.isfinite(a).all() for a in (stations, edges, velocity, fraction, constants))
            or min(coflow_m_s, species_density_kg_m3, ambient_density_kg_m3,
                   maximum_step_m, turbulent_schmidt) <= 0.
            or min(viscosity_m2_s, diffusivity_m2_s, eddy_coefficient) < 0.):
        raise ValueError("Expected finite ordered coordinates and forward jet flow")

    inv_density = (1. / ambient_density_kg_m3
                   + fraction * (1. / species_density_kg_m3 - 1. / ambient_density_kg_m3))
    mass_flow = np.pi * np.diff(edges**2) * velocity / inv_density
    mass_spacing = .5 * (mass_flow[:-1] + mass_flow[1:])
    radius_profiles, velocity_profiles, fraction_profiles, buoyancy_profiles = [], [], [], []
    integrated_buoyancy = 0.
    position = 0.
    for station in stations:
        count = int(np.ceil((station - position) / maximum_step_m))
        step = (station - position) / count if count else 0.
        for index in range(count + 1):
            inv_density = (1. / ambient_density_kg_m3
                           + fraction * (1. / species_density_kg_m3 - 1. / ambient_density_kg_m3))
            squared_edges = np.r_[0., np.cumsum(mass_flow * inv_density / (np.pi * velocity))]
            radius = np.sqrt(.5 * (squared_edges[:-1] + squared_edges[1:]))
            if index == count:
                break
            excess = velocity - coflow_m_s
            peak = max(excess[0], 0.)
            half_index = np.flatnonzero(excess[1:] <= .5 * peak)
            half_radius = radius[-1]
            if peak and half_index.size:
                j = half_index[0]
                half_radius = np.interp(.5 * peak, excess[j:j+2][::-1], radius[j:j+2][::-1])
            eddy_length = half_radius
            if development_slope is not None:
                eddy_length = min(half_radius, development_slope * (position + (index + .5) * step))
            eddy = eddy_coefficient * peak * eddy_length
            if taper_eddy_at_edge:
                normalized_radius = np.sqrt(squared_edges[1:-1]) / half_radius
                # Keep the core closure, reduce exchange in intermittent outer air.
                taper = np.clip(2.5 - normalized_radius, 0., 1.)
                eddy = eddy * taper**2 * (3. - 2. * taper)
            face_density = 2. / (inv_density[:-1] + inv_density[1:])
            face_velocity = .5 * (velocity[:-1] + velocity[1:])
            geometry = (4. * np.pi**2 * squared_edges[1:-1] * face_density**2
                        * face_velocity / mass_spacing)
            velocity = _march_diffusion(velocity, geometry * (viscosity_m2_s + eddy),
                                        mass_flow, step)
            if axial_gravity_m_s2:
                # Integrate u du/dz = g (rho_air/rho - 1) with composition
                # frozen in the force substep. The diffusive momentum flux
                # has already exchanged equal and opposite face forces.
                acceleration = axial_gravity_m_s2 * fraction * (
                    ambient_density_kg_m3 / species_density_kg_m3 - 1.)
                kinetic = velocity**2 + 2. * step * acceleration
                if np.any(kinetic <= 0.):
                    raise ValueError("Axial flow stalled; the marching jet assumption no longer applies")
                accelerated = np.sqrt(kinetic)
                integrated_buoyancy += float(np.dot(mass_flow, 2. * step * acceleration /
                                                    (accelerated + velocity)))
                velocity = accelerated
            fraction = _march_diffusion(fraction, geometry * (diffusivity_m2_s + eddy / turbulent_schmidt),
                                        mass_flow, step)
        radius_profiles.append(radius)
        velocity_profiles.append(velocity)
        fraction_profiles.append(fraction)
        buoyancy_profiles.append(integrated_buoyancy)
        position = station
    return RoundJetProfiles(stations, np.asarray(radius_profiles), np.asarray(velocity_profiles),
                            np.asarray(fraction_profiles), mass_flow, np.asarray(buoyancy_profiles))
