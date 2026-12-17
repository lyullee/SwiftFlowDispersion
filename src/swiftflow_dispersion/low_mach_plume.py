"""Isothermal binary-mixture reference on a three-dimensional staggered grid."""
from dataclasses import dataclass

import numpy as np
from scipy.fft import dct, dst, idct, idst
from scipy.sparse.linalg import LinearOperator, cg

from .line_plume_volume import _average, _cut, _eddy_stress, _pad_faces


def divergence(faces, width):
    return sum(np.diff(face, axis=i) for i, face in enumerate(faces)) / width


def _gradient(cell, width, floor_open=None):
    """Zero pressure at the open faces and zero normal correction at the floor."""
    faces = []
    for i in range(3):
        aligned = np.moveaxis(cell, i, 0)
        low = 2. * aligned[:1] if i else (
            np.zeros_like(aligned[:1]) if floor_open is None else 2. * aligned[:1] * floor_open)
        face = np.concatenate((low, np.diff(aligned, axis=0), -2. * aligned[-1:])) / width
        faces.append(np.moveaxis(face, 0, i))
    return faces


class OpenPressureProjection:
    """Project native face velocities to the specified cell divergence."""

    def __init__(self, shape, width, floor_open=None):
        self.shape = shape
        self.width = width
        self.floor_open = floor_open
        eigenvalues = [4. * np.sin(np.pi * (np.arange(n) + shift) / (2. * n))**2 / width**2
                       for n, shift in zip(shape, (.5, 1., 1.), strict=True)]
        z, y, x = eigenvalues
        self.denominator = z[:, None, None] + y[None, :, None] + x[None, None, :]
        self.previous = None

    def _constant_inverse(self, vector):
        field = vector.reshape(self.shape)
        field = dst(dst(dct(field, type=4, axis=0, norm="ortho"),
                        type=2, axis=1, norm="ortho"), type=2, axis=2, norm="ortho")
        field /= self.denominator
        return idct(idst(idst(field, type=2, axis=2, norm="ortho"),
                         type=2, axis=1, norm="ortho"), type=4, axis=0, norm="ortho").ravel()

    def project(self, velocities, density, target, *, variable=True):
        width = self.width
        rhs = (target - divergence(velocities, width)).ravel()
        mobility = [1. / _average(_pad_faces(density, i), i) for i in range(3)] if variable else [1.] * 3

        def apply(vector):
            grad = _gradient(vector.reshape(self.shape), width, self.floor_open)
            return -divergence([c * g for c, g in zip(mobility, grad, strict=True)], width).ravel()

        if self.floor_open is not None or (variable and np.ptp(density) > 0.):
            size = len(rhs)
            operator = LinearOperator((size, size), matvec=apply, dtype=float)
            preconditioner = LinearOperator((size, size), matvec=self._constant_inverse, dtype=float)
            pressure, info = cg(operator, rhs, x0=self.previous, M=preconditioner,
                                rtol=2e-10, atol=1e-11, maxiter=80)
            if info != 0:
                raise RuntimeError(f"Open pressure iteration failed ({info})")
        else:
            pressure = self._constant_inverse(rhs) * (float(density.flat[0]) if variable else 1.)
        self.previous = pressure
        for velocity, c, g in zip(velocities, mobility, _gradient(pressure.reshape(self.shape), width, self.floor_open),
                                  strict=True):
            velocity -= c * g
        error = np.max(abs(divergence(velocities, width) - target))
        return pressure.reshape(self.shape), float(error)


def _diffusive_flux(fraction, density, diffusivity, width):
    # No diffusive boundary mass flux. Advection handles open-face inflow.
    fluxes = []
    for i in range(3):
        diffusive = -_average(density * diffusivity, i) * np.diff(fraction, axis=i) / width
        fluxes.append(np.pad(diffusive, [(1, 1) if j == i else (0, 0) for j in range(3)]))
    return fluxes


def _upwind(speed, values, axis, reconstruct):
    left, right = _cut(values, axis, 0, -1), _cut(values, axis, 1)
    if reconstruct:
        difference = np.diff(values, axis=axis)
        back, forward = _cut(difference, axis, 0, -1), _cut(difference, axis, 1)
        limited = np.where(back * forward > 0., np.sign(back) * np.minimum(abs(back), abs(forward)), 0.)
        slope = np.pad(limited, [(1, 1) if axis == i else (0, 0) for i in range(3)])
        left = left + .5 * _cut(slope, axis, 0, -1)
        right = right - .5 * _cut(slope, axis, 1)
    return np.where(speed >= 0., left, right)


def _transport_fluxes(velocities, fraction, species_density, air_density, diffusion, reconstruct=False,
                      floor_open=None):
    total, species = [], []
    dv = 1. / species_density - 1. / air_density
    for i, (speed, diffusive) in enumerate(zip(velocities, diffusion, strict=True)):
        inside = np.moveaxis(fraction, i, 0)
        outside_low = np.ones_like(inside[:1]) if i == 0 else np.zeros_like(inside[:1])
        if i == 0 and floor_open is not None:
            outside_low[:, floor_open] = 0.
        extended = np.concatenate((outside_low, inside, np.zeros_like(inside[-1:])), axis=0)
        upwind = _upwind(speed, np.moveaxis(extended, 0, i), i, reconstruct)
        mass = speed / (1. / air_density + dv * upwind)
        total.append(mass)
        species.append(mass * upwind + diffusive)
    return total, species


def _advance_momentum(velocities, mass_fluxes, old_density, new_density, stress,
                      width, dt, viscosity, air_density, gravity, reconstruct=False):
    provisional = []
    for i, velocity in enumerate(velocities):
        core = _cut(velocity, i, 1, -1)
        old = _average(old_density, i)
        new = _average(new_density, i)
        transport = np.zeros_like(core)
        viscous = np.zeros_like(core)
        for j, mass in enumerate(mass_fluxes):
            # Each dual control-volume mass flux is the average of the two
            # cell mass fluxes sharing that face, including at the boundaries.
            advect = _average(mass, i)
            padded = velocity if i == j else _pad_faces(core, j, j == 0)
            transport += np.diff(advect * _upwind(advect, padded, j, reconstruct), axis=j) / width
            viscous += (np.diff(padded, n=2, axis=j) / width**2) * viscosity
        if stress is not None:
            viscous += stress[i]
        momentum = old * core + dt * (-transport + old * viscous)
        if i == 0:
            momentum += dt * gravity * (air_density - old)
        updated = velocity.copy()
        _cut(updated, i, 1, -1)[...] = momentum / new
        _cut(updated, i, -1)[...] = _cut(updated, i, -2, -1)
        if i:
            _cut(updated, i, 0, 1)[...] = _cut(updated, i, 1, 2)
        provisional.append(updated)
    return provisional


def _boundary_exchange(mass, species, floor_open=None):
    outward_mass = outward_species = side_in = 0.
    for i in range(3):
        lower, upper = _cut(mass[i], i, 0, 1), _cut(mass[i], i, -1)
        outward_mass += upper.sum() - lower.sum()
        outward_species += _cut(species[i], i, -1).sum() - _cut(species[i], i, 0, 1).sum()
        if i:
            side_in += np.maximum(lower, 0.).sum() + np.maximum(-upper, 0.).sum()
        elif floor_open is not None:
            side_in += np.maximum(lower[:, floor_open], 0.).sum()
    return np.array([outward_mass, outward_species, side_in])


def _finish_stages(initial_v, initial_rho, last_v, last_rho, final_rho):
    """Average the initial and final conservative dual-volume momenta."""
    combined = []
    for i, (initial, last) in enumerate(zip(initial_v, last_v, strict=True)):
        p0 = _average(_pad_faces(initial_rho, i), i) * initial
        p1 = _average(_pad_faces(last_rho, i), i) * last
        combined.append(.5 * (p0 + p1) / _average(_pad_faces(final_rho, i), i))
    return combined


@dataclass(frozen=True)
class PlumeResult:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    means: dict
    stats: dict
    center_series: np.ndarray


def run_heavy_density_contrast_plume(*, width, shape, inlet, species_density, air_density,
                                     duration, average_start, gravity=9.81, variable=True,
                                     smagorinsky=.17, viscosity=1.5e-5, diffusivity=7e-5,
                                     inlet_perturbation=None, progress=None, reconstruct_species=False,
                                     reconstruct_momentum=False, rk2=False, floor_open=None):
    """Advance a round floor inlet; all other domain faces are pressure-open."""
    if not 0. <= average_start < duration or min(shape) < 2 or inlet.shape != shape[1:]:
        raise ValueError("Expected a floor inlet matching the grid and a nonempty averaging window")
    if floor_open is not None and (floor_open.shape != inlet.shape or floor_open.dtype != np.bool_
                                   or np.any(floor_open & (inlet != 0.))):
        raise ValueError("Open floor cells must be disjoint from the prescribed inlet")
    rho = np.full(shape, air_density)
    species = np.zeros(shape)
    v = [np.zeros(tuple(n + int(i == j) for j, n in enumerate(shape))) for i in range(3)]
    v[0][0] = inlet
    project = OpenPressureProjection(shape, width, floor_open)
    dv = 1. / species_density - 1. / air_density
    totals = {key: np.zeros(shape) for key in ("u", "v", "w", "Y", "pressure")}
    weighted = {key: np.zeros(shape) for key in ("u", "v", "w", "Y")}
    density_time = np.zeros(shape)
    center_series = []
    center_y = slice((shape[1] - 1) // 2, shape[1] // 2 + 1)
    center_x = slice((shape[2] - 1) // 2, shape[2] // 2 + 1)
    center = (slice(None), center_y, center_x)
    z = (np.arange(shape[0]) + .5) * width
    elapsed = maximum_eos = maximum_divergence = mass_out = species_out = 0.
    pressure_minimum = np.inf
    steps = 0
    side_in = 0.
    report_t = 2.
    preceding_dt = 0.

    def prepare(rho, species, v, time):
        prescribed = inlet if inlet_perturbation is None else inlet_perturbation(time)
        v[0][0] = prescribed if floor_open is None else np.where(floor_open, v[0][1], prescribed)
        fraction = species / rho
        eddy, stress = 0., None
        if smagorinsky:
            eddy, stress = _eddy_stress(v, width, smagorinsky, (True, False, False),
                                       (False, False, False))
        diff = _diffusive_flux(fraction, rho, diffusivity + eddy / .7, width)
        pressure, error = project.project(v, rho, -dv * divergence(diff, width), variable=variable)
        return fraction, eddy, stress, diff, pressure, error

    def transport(rho, species, v, fraction, stress, diff, dt):
        mass, gas = _transport_fluxes(v, fraction, species_density, air_density, diff,
                                      reconstruct_species, floor_open)
        new_rho = rho - dt * divergence(mass, width)
        new_species = species - dt * divergence(gas, width)
        if new_species.min() < -1e-9 or np.min(new_rho - new_species) < -1e-9:
            raise RuntimeError("Nonpositive component in low-Mach transport")
        new_v = _advance_momentum(v, mass, rho, new_rho, stress, width, dt,
                                  viscosity, air_density, gravity, reconstruct_momentum)
        return new_rho, new_species, new_v, _boundary_exchange(mass, gas, floor_open)

    while elapsed < duration:
        fraction, eddy, stress, diff, pressure, error = prepare(rho, species, v, elapsed)
        maximum_divergence = max(maximum_divergence, error)
        stability = sum(np.max(abs(face)) for face in v) / width
        stability += 6. * (max(viscosity, diffusivity) + np.max(eddy) / .7) / width**2
        end = min(duration, elapsed + min(.03, .38 / max(stability, .01)))
        dt = end - elapsed
        new_rho, new_species, new_v, boundary = transport(rho, species, v, fraction, stress, diff, dt)
        if rk2:
            f1, _, s1, j1, _, err1 = prepare(new_rho, new_species, new_v, end)
            maximum_divergence = max(maximum_divergence, err1)
            last_rho, last_species, last_v, boundary1 = transport(new_rho, new_species, new_v, f1, s1, j1, dt)
            new_rho = .5 * (rho + last_rho)
            new_species = .5 * (species + last_species)
            new_v = _finish_stages(v, rho, last_v, last_rho, new_rho)
            boundary = .5 * (boundary + boundary1)
        maximum_eos = max(maximum_eos, float(np.max(abs(new_rho / air_density + dv * new_species - 1.))))
        outward_mass, outward_species, inward_air = dt * width**2 * boundary
        mass_out += outward_mass
        species_out += outward_species
        side_in += inward_air
        weight = end - max(elapsed, average_start)
        if weight > 0.:
            centered_velocity = [_average(v[i], i) for i in range(3)]
            for i, key in enumerate(("w", "v", "u")):
                totals[key] += weight * centered_velocity[i]
                weighted[key] += weight * rho * centered_velocity[i]
            totals["Y"] += weight * fraction
            weighted["Y"] += weight * species
            density_time += weight * rho
            # The impulse corrects the preceding explicit momentum advance.
            pressure_pa = pressure / (preceding_dt or dt)
            totals["pressure"] += weight * pressure_pa
            pressure_minimum = min(pressure_minimum, float(np.min(pressure_pa)))
            profiles = [np.mean(field[center], axis=(1, 2)) for field in (fraction, centered_velocity[0])]
            center_series.append((elapsed, *(np.interp(height, z, field)
                                              for height in (.4, .6) for field in profiles)))
        v = new_v
        rho, species = new_rho, new_species
        elapsed = end
        preceding_dt = dt
        steps += 1
        if progress and elapsed >= report_t:
            progress(elapsed, steps)
            report_t += 2.
    coordinates = [(np.arange(n) + .5) * width for n in shape]
    z, y, x = coordinates
    stats = dict(steps=steps, eos_residual=maximum_eos, divergence_residual_s=maximum_divergence,
                 mass_residual_kg=float((rho.sum() - np.prod(shape) * air_density) * width**3 + mass_out),
                 species_residual_kg=float(species.sum() * width**3 + species_out),
                 side_air_in_kg=float(side_in), species_remaining_kg=float(species.sum() * width**3),
                 cumulative_ambient_boundary_inflow_kg=float(side_in),
                 minimum_pressure_pa=pressure_minimum)
    means = {k: value / (duration - average_start) for k, value in totals.items()}
    means.update({f"favre_{k}": value / density_time for k, value in weighted.items()})
    return PlumeResult(x - x.mean(), y - y.mean(), z, means, stats, np.asarray(center_series))
