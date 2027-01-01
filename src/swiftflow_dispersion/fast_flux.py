"""Optional compiled gather of the independent conservative flux stencil."""

import numpy as np
from numba import njit, prange

from .moisture import CP_AIR, CP_H2, M_AIR, M_H2, R


@njit(cache=True, nogil=True, error_model="numpy")
def dry_equilibrium(mass, cold, ambient, pressure_pa, lower, upper):
    """Evaluate the dry enthalpy inversion one cell at a time."""
    result = np.empty((3, mass.size))
    pressure_over_r = pressure_pa / R
    air_capacity = CP_AIR * M_AIR
    b = air_capacity * pressure_over_r
    for cell in range(mass.size):
        concentration = mass[cell]
        moles_h2 = concentration / M_H2
        capacity_h2 = CP_H2 * concentration
        lower_capacity = capacity_h2 + air_capacity * np.maximum(0., pressure_over_r / lower - moles_h2)
        upper_capacity = capacity_h2 + air_capacity * np.maximum(0., pressure_over_r / upper - moles_h2)
        energy = np.minimum(np.maximum(cold[cell], (ambient - upper) * upper_capacity),
                            (ambient - lower) * lower_capacity)
        cooling = energy / capacity_h2 if capacity_h2 > 0. else 0.
        temperature = np.minimum(np.maximum(ambient - cooling, lower), upper)
        has_air = ((concentration > 0. or (concentration == 0. and energy > 0.))
                   and moles_h2 * temperature < pressure_over_r)
        if has_air:
            a = capacity_h2 - air_capacity * moles_h2
            q = energy + b - a * ambient
            discriminant = np.maximum(0., q * q + 4 * a * b * ambient)
            mixed = (2 * b * ambient) / (q + np.sqrt(discriminant))
            temperature = np.minimum(np.maximum(mixed, lower), upper)
        total = pressure_over_r / temperature
        fraction = moles_h2 / total
        if fraction > 1 + 1e-8 or concentration < 0. or not np.isfinite(temperature):
            result[:, cell] = np.nan
        else:
            result[0, cell] = 100 * np.minimum(fraction, 1.)
            result[1, cell] = temperature
            result[2, cell] = concentration + M_AIR * (total - moles_h2)
    return result


@njit(inline="always")
def _interpolate_feedback_cells(mass, cold, ambient_k, cp_hydrogen, masses, temperatures, tables,
                                result, fallback, start, stop):
    mass_limit = masses[-1]
    low, high = temperatures[0], temperatures[-1]
    log_spacing_inv = (len(masses) - 2) / np.log(mass_limit / masses[1]) if len(masses) > 2 else 0.
    temp_spacing_inv = (len(temperatures) - 1) / (high - low) if high > low else 0.
    for index in range(start, stop):
        density = mass[index]
        inlet = ambient_k
        if density > 0:
            inlet -= cold[index] / (cp_hydrogen * density)
        if not (0 <= density <= mass_limit and low - 1e-9 <= inlet <= high + 1e-9):
            fallback[index] = True
            continue
        inlet = min(max(inlet, low), high)
        # The feedback table has a zero bin, a geometric positive mass axis,
        # and a linear temperature axis. Use the stored bounds to resolve
        # floating-point ties in the direct index calculation.
        i = 0
        if density >= masses[1] and len(masses) > 2:
            i = min(1 + int(np.log(density / masses[1]) * log_spacing_inv), len(masses) - 2)
            if density < masses[i]:
                i -= 1
            elif i < len(masses) - 2 and density >= masses[i + 1]:
                i += 1
        j = min(int((inlet - low) * temp_spacing_inv), len(temperatures) - 2)
        if inlet < temperatures[j]:
            j -= 1
        elif j < len(temperatures) - 2 and inlet >= temperatures[j + 1]:
            j += 1
        if not temperatures[j] <= inlet < temperatures[j + 1] and inlet != high:
            j = np.searchsorted(temperatures, inlet, side="right") - 1
        a = (density - masses[i]) / (masses[i + 1] - masses[i])
        b = (inlet - temperatures[j]) / (temperatures[j + 1] - temperatures[j])
        for variable in range(2):
            table = tables[variable]
            result[variable, index] = ((1 - a) * ((1 - b) * table[i, j] + b * table[i, j + 1])
                                       + a * ((1 - b) * table[i + 1, j] + b * table[i + 1, j + 1]))
        fallback[index] = not (np.isfinite(result[0, index]) and np.isfinite(result[1, index]))


@njit(cache=True, nogil=True)
def feedback_interpolate(mass, cold, ambient_k, cp_hydrogen, masses, temperatures, tables):
    """Interpolate the feedback table and mark cells requiring direct solves."""
    result = np.empty((2, mass.size))
    fallback = np.empty(mass.size, dtype=np.bool_)
    _interpolate_feedback_cells(mass, cold, ambient_k, cp_hydrogen, masses, temperatures, tables,
                                result, fallback, 0, mass.size)
    return result, fallback


@njit(cache=True, nogil=True, parallel=True)
def feedback_interpolate_parallel(mass, cold, ambient_k, cp_hydrogen, masses, temperatures, tables,
                                  workers):
    result = np.empty((2, mass.size))
    fallback = np.empty(mass.size, dtype=np.bool_)
    for worker in prange(workers):
        start = np.int64(worker) * mass.size // workers
        stop = (np.int64(worker) + 1) * mass.size // workers
        _interpolate_feedback_cells(mass, cold, ambient_k, cp_hydrogen, masses, temperatures, tables,
                                    result, fallback, start, stop)
    return result, fallback


@njit(inline="always")
def _exchange_plane(k, state, result, exited, dt, rates, xp, xn, yp, yn, zp, zn):
    nz, ny, nx, tracers = state.shape
    lower_k, upper_k = max(k - 1, 0), min(k + 1, nz - 1)
    for j in range(ny):
        lower_j, upper_j = max(j - 1, 0), min(j + 1, ny - 1)
        for i in range(nx):
            lower_i, upper_i = max(i - 1, 0), min(i + 1, nx - 1)
            keep = 1.0 - dt * rates[k, j, i]
            wx0 = dt * xp[k, j, i] if i > 0 else 0.
            wx1 = dt * xn[k, j, i + 1] if i + 1 < nx else 0.
            wy0 = dt * yp[k, j, i] if j > 0 else 0.
            wy1 = dt * yn[k, j + 1, i] if j + 1 < ny else 0.
            wz0 = dt * zp[k, j, i] if k > 0 else 0.
            wz1 = dt * zn[k + 1, j, i] if k + 1 < nz else 0.
            for tracer in range(tracers):
                updated = keep * state[k, j, i, tracer]
                updated += wx0 * state[k, j, lower_i, tracer]
                updated += wx1 * state[k, j, upper_i, tracer]
                updated += wy0 * state[k, lower_j, i, tracer]
                updated += wy1 * state[k, upper_j, i, tracer]
                updated += wz0 * state[lower_k, j, i, tracer]
                updated += wz1 * state[upper_k, j, i, tracer]
                result[k, j, i, tracer] = updated
            if 0 < i < nx - 1 and 0 < j < ny - 1 and 0 < k < nz - 1:
                continue
            for tracer in range(tracers):
                mass = state[k, j, i, tracer]
                if i == 0:
                    exited[tracer] += dt * xn[k, j, 0] * mass
                if i + 1 == nx:
                    exited[tracer] += dt * xp[k, j, nx] * mass
                if j == 0:
                    exited[tracer] += dt * yn[k, 0, i] * mass
                if j + 1 == ny:
                    exited[tracer] += dt * yp[k, ny, i] * mass
                if k == 0:
                    exited[tracer] += dt * zn[0, j, i] * mass
                if k + 1 == nz:
                    exited[tracer] += dt * zp[nz, j, i] * mass


@njit(cache=True, nogil=True)
def exchange(state, dt, rates, xp, xn, yp, yn, zp, zn):
    """Apply the same face operator to one or more colocated tracers."""
    result = np.empty_like(state)
    exited = np.zeros(state.shape[-1])
    for k in range(state.shape[0]):
        _exchange_plane(k, state, result, exited, dt, rates, xp, xn, yp, yn, zp, zn)
    return result, exited


@njit(cache=True, nogil=True, parallel=True)
def exchange_parallel(state, dt, rates, xp, xn, yp, yn, zp, zn):
    """Run independent planes with private boundary ledgers."""
    result = np.empty_like(state)
    exited = np.zeros((state.shape[0], state.shape[-1]))
    for k in prange(state.shape[0]):
        _exchange_plane(np.int64(k), state, result, exited[k], dt, rates, xp, xn, yp, yn, zp, zn)
    return result, exited.sum(axis=0)


@njit(inline="always")
def _advect_stratified_plane(k, state, result, exited, dt, rates):
    _, ny, nx, tracers = state.shape
    keep = 1. - dt * rates[k, 0]
    xp, xn, yp, yn = dt * rates[k, 1:]
    x_direction = int(xp > 0.) - int(xn > 0.)
    y_direction = int(yp > 0.) - int(yn > 0.)
    for j in range(ny):
        source_y = j - y_direction
        weight_y = (yp + yn) if 0 <= source_y < ny else 0.
        source_y = min(max(source_y, 0), ny - 1)
        for i in range(nx):
            source_x = i - x_direction
            weight_x = (xp + xn) if 0 <= source_x < nx else 0.
            source_x = min(max(source_x, 0), nx - 1)
            for tracer in range(tracers):
                mass = state[k, j, i, tracer]
                updated = keep * mass
                updated += weight_x * state[k, j, source_x, tracer]
                updated += weight_y * state[k, source_y, i, tracer]
                result[k, j, i, tracer] = updated
                if i == 0:
                    exited[tracer] += xn * mass
                if i + 1 == nx:
                    exited[tracer] += xp * mass
                if j == 0:
                    exited[tracer] += yn * mass
                if j + 1 == ny:
                    exited[tracer] += yp * mass


@njit(cache=True, nogil=True, parallel=True)
def advect_stratified_parallel(state, dt, rates):
    """Apply horizontally uniform, sign-definite winds to each layer."""
    result = np.empty_like(state)
    exited = np.zeros((state.shape[0], state.shape[-1]))
    for k in prange(state.shape[0]):
        level = np.int64(k)
        _advect_stratified_plane(level, state, result, exited[level], dt, rates)
    return result, exited.sum(axis=0)


@njit(inline="always")
def _remap_plane(k, state, result, exited, dt, rates, linear):
    _, ny, nx, channels = state.shape
    dx = dt * (rates[k, 1] - rates[k, 2])
    dy = dt * (rates[k, 3] - rates[k, 4])
    # A displacement beyond the entire domain has the same outflow as one
    # exactly spanning it. Keep the integer indexing representable.
    dx = min(max(dx, -nx), nx)
    dy = min(max(dy, -ny), ny)
    ix, iy = int(np.floor(dx)), int(np.floor(dy))
    fx, fy = dx - ix, dy - iy
    for j in range(ny):
        for i in range(nx):
            slope_x = slope_y = 0.
            mass = state[k, j, i, 0]
            if linear and mass > 0.:
                if 0 < i < nx - 1:
                    slope_x = _minmod(state[k, j, i - 1, 0], mass, state[k, j, i + 1, 0]) / mass
                if 0 < j < ny - 1:
                    slope_y = _minmod(state[k, j - 1, i, 0], mass, state[k, j + 1, i, 0]) / mass
            for dj in range(2):
                y = j + iy + dj
                wy = fy if dj else 1. - fy
                offset_y = .5 * (dj - fy)
                for di in range(2):
                    x = i + ix + di
                    fraction = wy * (fx if di else 1. - fx)
                    # The overlap centroid integrates a linear mass profile.
                    # Apply the resulting mass fraction to all colocated tracers.
                    fraction *= 1. + .5 * (di - fx) * slope_x + offset_y * slope_y
                    if fraction == 0.:
                        continue
                    if 0 <= x < nx and 0 <= y < ny:
                        for c in range(channels):
                            result[k, y, x, c] += fraction * state[k, j, i, c]
                    else:
                        for c in range(channels):
                            exited[c] += fraction * state[k, j, i, c]


@njit(cache=True, nogil=True)
def remap_stratified(state, dt, rates, linear):
    """Translate horizontal cell areas with optional limited reconstruction."""
    result = np.zeros_like(state)
    exited = np.zeros(state.shape[-1])
    for k in range(state.shape[0]):
        _remap_plane(k, state, result, exited, dt, rates, linear)
    return result, exited


@njit(cache=True, nogil=True, parallel=True)
def remap_stratified_parallel(state, dt, rates, linear):
    """Use independent horizontal planes and boundary ledgers."""
    result = np.zeros_like(state)
    exited = np.zeros((state.shape[0], state.shape[-1]))
    for k in prange(state.shape[0]):
        level = np.int64(k)
        _remap_plane(level, state, result, exited[level], dt, rates, linear)
    return result, exited.sum(axis=0)


@njit(inline="always")
def _diffuse_vertical_row(state, faces, dt, elimination, j):
    nz, _, nx, tracers = state.shape
    for k in range(nz):
        for i in range(nx):
            upper = dt * faces[k + 1, j, i]
            if k == 0:
                inverse = 1. / (1. + upper)
                for tracer in range(tracers):
                    state[k, j, i, tracer] *= inverse
            else:
                lower = dt * faces[k, j, i]
                inverse = 1. / (1. + upper + lower * (1. - elimination[k - 1, j, i]))
                for tracer in range(tracers):
                    rhs = state[k, j, i, tracer] + lower * state[k - 1, j, i, tracer]
                    state[k, j, i, tracer] = rhs * inverse
            elimination[k, j, i] = upper * inverse
    for k in range(nz - 2, -1, -1):
        for i in range(nx):
            upper = elimination[k, j, i]
            for tracer in range(tracers):
                state[k, j, i, tracer] += upper * state[k + 1, j, i, tracer]


@njit(cache=True, nogil=True)
def diffuse_vertical(state, faces, dt, elimination):
    """Apply a zero-flux conservative backward Euler solve in each column."""
    for j in range(state.shape[1]):
        _diffuse_vertical_row(state, faces, dt, elimination, j)


@njit(cache=True, nogil=True, parallel=True)
def diffuse_vertical_parallel(state, faces, dt, elimination):
    for j in prange(state.shape[1]):
        _diffuse_vertical_row(state, faces, dt, elimination, np.int64(j))


@njit(inline="always")
def _minmod(left, center, right):
    a, b = center - left, right - center
    if a > 0. and b > 0.:
        return min(a, b)
    if a < 0. and b < 0.:
        return max(a, b)
    return 0.


@njit(cache=True, nogil=True)
def exchange_muscl(state, dt, solid, xp, xn, yp, yn, zp, zn, u, v, w):
    """Limited reconstruction of advective face amounts, with shared tracer weights."""
    result = np.zeros_like(state)
    nz, ny, nx, tracers = state.shape
    exited = np.zeros(tracers)
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                if solid[k, j, i]:
                    for tracer in range(tracers):
                        result[k, j, i, tracer] = state[k, j, i, tracer]
                    continue
                mass = state[k, j, i, 0]
                if mass == 0.:
                    has_state = False
                    for tracer in range(1, tracers):
                        has_state = has_state or state[k, j, i, tracer] != 0.
                    if not has_state:
                        continue
                base = (dt * xn[k, j, i], dt * xp[k, j, i+1], dt * yn[k, j, i], dt * yp[k, j+1, i],
                        dt * zn[k, j, i], dt * zp[k+1, j, i])
                sx = sy = sz = 0.
                if mass > 0.:
                    if 0 < i < nx-1 and not (solid[k, j, i-1] or solid[k, j, i+1]):
                        sx = .5 * _minmod(state[k, j, i-1, 0], mass, state[k, j, i+1, 0]) / mass
                    if 0 < j < ny-1 and not (solid[k, j-1, i] or solid[k, j+1, i]):
                        sy = .5 * _minmod(state[k, j-1, i, 0], mass, state[k, j+1, i, 0]) / mass
                    if 0 < k < nz-1 and not (solid[k-1, j, i] or solid[k+1, j, i]):
                        sz = .5 * _minmod(state[k-1, j, i, 0], mass, state[k+1, j, i, 0]) / mass
                cx0, cx1 = dt * max(-u[k, j, i], 0.), dt * max(u[k, j, i+1], 0.)
                cy0, cy1 = dt * max(-v[k, j, i], 0.), dt * max(v[k, j+1, i], 0.)
                cz0, cz1 = dt * max(-w[k, j, i], 0.), dt * max(w[k+1, j, i], 0.)
                correction = (-sx * cx0 * (1. - cx0), sx * cx1 * (1. - cx1),
                              -sy * cy0 * (1. - cy0), sy * cy1 * (1. - cy1),
                              -sz * cz0 * (1. - cz0), sz * cz1 * (1. - cz1))
                base_out = sum(base)
                extra_out = sum(correction)
                damping = min(1., (1. - base_out) / extra_out) if extra_out > 0. else 1.
                kept = max(0., 1. - base_out - damping * extra_out)
                for tracer in range(tracers):
                    result[k, j, i, tracer] += kept * state[k, j, i, tracer]
                neighbors = ((k, j, i-1), (k, j, i+1), (k, j-1, i), (k, j+1, i), (k-1, j, i), (k+1, j, i))
                for face in range(6):
                    fraction = base[face] + damping * correction[face]
                    if fraction == 0.:
                        continue
                    nk, nj, ni = neighbors[face]
                    if 0 <= nk < nz and 0 <= nj < ny and 0 <= ni < nx:
                        for tracer in range(tracers):
                            result[nk, nj, ni, tracer] += fraction * state[k, j, i, tracer]
                    else:
                        for tracer in range(tracers):
                            exited[tracer] += fraction * state[k, j, i, tracer]
    return result, exited


@njit(inline="always")
def _momentum_planes(state, velocity, air_kg, cap, start, stop, time_weight):
    _, ny, nx, _ = state.shape
    active_x = active_y = active_z = False
    peak = 0.
    for k in range(start, stop):
        for j in range(ny):
            for i in range(nx):
                mass = air_kg + state[k, j, i, 0]
                x, y, z = state[k, j, i, 2], state[k, j, i, 3], state[k, j, i, 4]
                if x == 0. and y == 0. and z == 0.:
                    vx, vy, vz = 0., 0., 0.
                else:
                    magnitude = np.sqrt(x*x + y*y + z*z)
                    scale = time_weight / max(mass, magnitude / cap)
                    peak = max(peak, min(cap, magnitude / mass))
                    vx, vy, vz = x * scale, y * scale, z * scale
                velocity[0, k, j, i] = vx
                velocity[1, k, j, i] = vy
                velocity[2, k, j, i] = vz
                active_x = active_x or vx != 0.
                active_y = active_y or vy != 0.
                active_z = active_z or vz != 0.
    return peak * time_weight, active_x, active_y, active_z


@njit(cache=True, nogil=True)
def momentum_velocity(state, air_kg, cap, time_weight=1.):
    """Calculate capped excess velocity and identify active directions."""
    nz, ny, nx, _ = state.shape
    velocity = np.empty((3, nz, ny, nx))
    peak, x, y, z = _momentum_planes(state, velocity, air_kg, cap, 0, nz, time_weight)
    return velocity, peak, np.array((x, y, z))


@njit(cache=True, nogil=True, parallel=True)
def momentum_velocity_parallel(state, air_kg, cap, band_count, time_weight=1.):
    """Spread independent vertical bands across the existing thread pool."""
    nz, ny, nx, _ = state.shape
    velocity = np.empty((3, nz, ny, nx))
    bands = min(band_count, nz)
    peaks = np.empty(bands)
    directions = np.empty((bands, 3), dtype=np.bool_)
    for band in prange(bands):
        start = np.int64(band) * nz // bands
        stop = (np.int64(band) + 1) * nz // bands
        peak, x, y, z = _momentum_planes(state, velocity, air_kg, cap, start, stop, time_weight)
        peaks[band] = peak
        directions[band, 0] = x
        directions[band, 1] = y
        directions[band, 2] = z
    active = np.zeros(3, dtype=np.bool_)
    peak = 0.
    for band in range(bands):
        peak = max(peak, peaks[band])
        for component in range(3):
            active[component] = active[component] or directions[band, component]
    return velocity, peak, active


@njit(cache=True, nogil=True)
def accumulate_trapezoid(average, before, after, half_step):
    """Accumulate mass and cold deficit without temporary tracer arrays."""
    nz, ny, nx, _ = average.shape
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                average[k, j, i, 0] += half_step * (before[k, j, i, 0] + after[k, j, i, 0])
                average[k, j, i, 1] += half_step * (before[k, j, i, 1] + after[k, j, i, 1])


@njit(cache=True, nogil=True)
def inject_sources(state, emitted, indices, rates, dt, first=0, stop=None):
    """Apply all active sources in input order and update the release ledger."""
    end = rates.shape[1] if stop is None else stop
    for source in range(indices.shape[0]):
        k, j, i = indices[source, 0], indices[source, 1], indices[source, 2]
        for tracer in range(first, end):
            contribution = rates[source, tracer] * dt
            state[k, j, i, tracer] += contribution
            emitted[tracer] += contribution


@njit(cache=True, nogil=True)
def collect_feedback(state, solid, volume, cutoff, indices, samples, limit):
    """Gather occupied fluid cells in storage order into reusable buffers."""
    count = 0
    for cell in range(limit):
        if state[cell, 0] > cutoff and not solid[cell]:
            indices[count] = cell
            samples[0, count] = state[cell, 0] / volume
            samples[1, count] = state[cell, 1] / volume
            count += 1
    return count


@njit(cache=True, nogil=True)
def apply_feedback(state, indices, temperature, density, slip, ambient_density, ground_heat_cells,
                   ground_target, heat_scale, cp_h2, gravity, length, dt, slip_channel, transient):
    """Update ground heat and vertical slip in one traversal of occupied cells."""
    heat = drive = drag_total = rise = sink = 0.
    invalid = 0
    for pos in range(indices.size):
        cell = indices[pos]
        valid = np.isfinite(temperature[pos]) and np.isfinite(density[pos])
        invalid += not valid
        if heat_scale and cell < ground_heat_cells.size and ground_heat_cells[cell] and valid:
            delta = max(ground_target - temperature[pos], 0.)
            q = min(heat_scale * delta, cp_h2 * state[cell, 0] * delta, state[cell, 1])
            state[cell, 1] -= q
            heat += q
        if not length:
            continue
        acceleration = (gravity * (ambient_density - density[pos]) / max(ambient_density, density[pos])
                        if valid else 0.)
        if transient:
            cell_mass = state[cell, 0]
            accelerated = state[cell, slip_channel] / cell_mass + dt * acceleration
            updated = 2. * accelerated / (1. + np.sqrt(1. + (4. * dt / length) * abs(accelerated)))
            drive += cell_mass * acceleration
            drag_total += cell_mass * (accelerated - updated)
            state[cell, slip_channel] = cell_mass * updated
        else:
            updated = np.sign(acceleration) * np.sqrt(abs(acceleration) * length)
        slip[cell] = updated
        rise = max(rise, updated)
        sink = min(sink, updated)
    return heat, dt * drive, drag_total, rise, sink, invalid


@njit(inline="always")
def _internal_faces(state, result, speed, solid, scale, axis, k0, k1, j0, j1):
    nz, ny, nx = solid.shape
    dk, dj, di = int(axis == 0), int(axis == 1), int(axis == 2)
    half_scale = 0.5 * scale
    for k in range(k0, min(k1, nz - dk)):
        for j in range(j0, min(j1, ny - dj)):
            for i in range(nx - di):
                rk, rj, ri = k + dk, j + dj, i + di
                if solid[k, j, i] or solid[rk, rj, ri]:
                    continue
                coefficient = (speed[k, j, i] + speed[rk, rj, ri]) * half_scale
                if coefficient == 0:
                    continue
                donor_k, donor_j, donor_i = (k, j, i) if coefficient > 0. else (rk, rj, ri)
                for tracer in range(state.shape[-1]):
                    flux = coefficient * state[donor_k, donor_j, donor_i, tracer]
                    result[k, j, i, tracer] -= flux
                    result[rk, rj, ri, tracer] += flux


@njit(cache=True, nogil=True)
def internal_exchange(state, speed, solid, scale, axis):
    """Calculate one split internal drift with shared upwind face fluxes."""
    result = state.copy()
    nz, ny, _ = solid.shape
    _internal_faces(state, result, speed, solid, scale, axis, 0, nz, 0, ny)
    return result


@njit(cache=True, nogil=True)
def terminal_vertical_exchange(state, speed, solid, scale):
    """Apply the NumPy terminal-slip fluxes in their original cell order."""
    result = state.copy()
    nz, ny, _ = solid.shape
    # Each cell loses its upper flux before receiving its lower flux.
    for k in range(nz - 2, -1, -1):
        _internal_faces(state, result, speed, solid, scale, 0, k, k + 1, 0, ny)
    return result


@njit(inline="always")
def _gather_drift_plane(k, state, result, speed, solid, half_scale, axis):
    nz, ny, nx, tracers = state.shape
    dk, dj, di = int(axis == 0), int(axis == 1), int(axis == 2)
    for j in range(ny):
        for i in range(nx):
            left_k, left_j, left_i = k - dk, j - dj, i - di
            right_k, right_j, right_i = k + dk, j + dj, i + di
            left = right = 0.
            if not solid[k, j, i]:
                center = speed[k, j, i]
                if left_k >= 0 and left_j >= 0 and left_i >= 0 and not solid[left_k, left_j, left_i]:
                    left = (speed[left_k, left_j, left_i] + center) * half_scale
                if right_k < nz and right_j < ny and right_i < nx and not solid[right_k, right_j, right_i]:
                    right = (center + speed[right_k, right_j, right_i]) * half_scale
            if left < 0.:
                left_k, left_j, left_i = k, j, i
            if right > 0.:
                right_k, right_j, right_i = k, j, i
            for tracer in range(tracers):
                value = state[k, j, i, tracer]
                # The conservative scatter visits the lower face first.
                if left != 0.:
                    value += left * state[left_k, left_j, left_i, tracer]
                if right != 0.:
                    value -= right * state[right_k, right_j, right_i, tracer]
                result[k, j, i, tracer] = value


@njit(cache=True, nogil=True, parallel=True)
def internal_exchange_parallel(state, speed, solid, scale, axis, band_count=0, out=None):
    """Gather the same upwind drift into independently written planes."""
    result = np.empty_like(state) if out is None else out
    nz = state.shape[0]
    bands = min(band_count, nz) if band_count else nz
    half_scale = 0.5 * scale
    for worker_index in prange(bands):
        start = np.int64(worker_index) * nz // bands
        stop = (np.int64(worker_index) + 1) * nz // bands
        for k in range(start, stop):
            _gather_drift_plane(k, state, result, speed, solid, half_scale, axis)
    return result


@njit(inline="always")
def _damp_and_accumulate_plane(k, average, before, after, half_step, fraction, damped):
    _, ny, nx, _ = after.shape
    for j in range(ny):
        for i in range(nx):
            for component in range(3):
                amount = fraction * after[k, j, i, component + 2]
                after[k, j, i, component + 2] -= amount
                damped[component] += amount
            average[k, j, i, 0] += half_step * (before[k, j, i, 0] + after[k, j, i, 0])
            average[k, j, i, 1] += half_step * (before[k, j, i, 1] + after[k, j, i, 1])


@njit(cache=True, nogil=True)
def damp_and_accumulate(average, before, after, half_step, fraction):
    """Damp existing impulse and accumulate the two independent scalars."""
    damped = np.zeros(3)
    for k in range(after.shape[0]):
        _damp_and_accumulate_plane(k, average, before, after, half_step, fraction, damped)
    return damped


@njit(cache=True, nogil=True, parallel=True)
def damp_and_accumulate_parallel(average, before, after, half_step, fraction):
    """Use an independent momentum ledger for each vertical plane."""
    damped = np.zeros((after.shape[0], 3))
    for k in prange(after.shape[0]):
        _damp_and_accumulate_plane(np.int64(k), average, before, after, half_step, fraction, damped[k])
    return damped.sum(axis=0)


@njit(cache=True, nogil=True)
def advance_cut_exchange(state, dt, outward, lost_rate, recipients, offsets, rates):
    """Apply the donor-oriented cut-network stencil, skipping exact zero states."""
    update = np.zeros_like(state)
    loss = np.zeros(state.shape[1])
    for donor in range(len(outward)):
        active = False
        for channel in range(state.shape[1]):
            active |= state[donor, channel] != 0.
        if not active:
            continue
        retained = 1. - dt * outward[donor]
        escaped = dt * lost_rate[donor]
        for channel in range(state.shape[1]):
            update[donor, channel] += retained * state[donor, channel]
            loss[channel] += escaped * state[donor, channel]
        for edge in range(offsets[donor], offsets[donor + 1]):
            receiver = recipients[edge]
            fraction = dt * rates[edge]
            for channel in range(state.shape[1]):
                update[receiver, channel] += fraction * state[donor, channel]
    return update, loss


@njit(cache=True, nogil=True)
def advance_cut_exchange_into(state, dt, outward, lost_rate, recipients, offsets, rates, update):
    """Apply the three-channel donor stencil into a reusable destination."""
    update.fill(0.)
    escaped_mass = escaped_cold = escaped_momentum = 0.
    for donor in range(len(outward)):
        mass, cold, momentum = state[donor, 0], state[donor, 1], state[donor, 2]
        if mass == 0. and cold == 0. and momentum == 0.:
            continue
        retained = 1. - dt * outward[donor]
        escaped = dt * lost_rate[donor]
        update[donor, 0] += retained * mass
        update[donor, 1] += retained * cold
        update[donor, 2] += retained * momentum
        escaped_mass += escaped * mass
        escaped_cold += escaped * cold
        escaped_momentum += escaped * momentum
        for edge in range(offsets[donor], offsets[donor + 1]):
            receiver = recipients[edge]
            fraction = dt * rates[edge]
            update[receiver, 0] += fraction * mass
            update[receiver, 1] += fraction * cold
            update[receiver, 2] += fraction * momentum
    return np.array((escaped_mass, escaped_cold, escaped_momentum))


@njit(cache=True, nogil=True, parallel=True)
def gather_cut_exchange_parallel(state, dt, outward, lost_rate, donors, offsets, rates, exits, update):
    """Own one receiving cell per iteration and sum in the serial donor order."""
    for receiver in prange(len(outward)):
        mass = cold = momentum = 0.
        for edge in range(offsets[receiver], offsets[receiver+1]):
            donor = donors[edge]
            if donor == receiver:
                fraction = 1. - dt * outward[receiver]
            else:
                fraction = dt * rates[edge]
            mass += fraction * state[donor, 0]
            cold += fraction * state[donor, 1]
            momentum += fraction * state[donor, 2]
        update[receiver, 0] = mass
        update[receiver, 1] = cold
        update[receiver, 2] = momentum
    escaped_mass = escaped_cold = escaped_momentum = 0.
    for donor in exits:
        fraction = dt * lost_rate[donor]
        escaped_mass += fraction * state[donor, 0]
        escaped_cold += fraction * state[donor, 1]
        escaped_momentum += fraction * state[donor, 2]
    return np.array((escaped_mass, escaped_cold, escaped_momentum))


@njit(cache=True, nogil=True)
def cut_vertical_faces_into(slip, left, right, area, volume, weights, moving, forward, reverse,
                            touched, seen, outgoing, incoming):
    """Keep active faces in reference order and reset the CFL workspace for reuse."""
    count = node_count = 0
    for face in range(len(left)):
        low, high = left[face], right[face]
        a, b = slip[low], slip[high]
        if a == 0. and b == 0.:
            continue
        if weights is None:
            velocity = .5 * (a + b)
        else:
            weight = weights[face]
            velocity = weight * a + (1. - weight) * b
        flux = velocity * area[face]
        if flux == 0.:
            continue
        a = max(flux, 0.) / volume[low]
        b = max(-flux, 0.) / volume[high]
        outgoing[low] += a
        incoming[high] += b
        moving[count] = face
        forward[count], reverse[count] = a, b
        count += 1
        for node in (low, high):
            if not seen[node]:
                seen[node] = True
                touched[node_count] = node
                node_count += 1
    peak = 0.
    for index in range(node_count):
        node = touched[index]
        peak = max(peak, outgoing[node] + incoming[node])
        outgoing[node] = incoming[node] = 0.
        seen[node] = False
    return count, node_count, peak


@njit(cache=True, nogil=True)
def apply_cut_vertical_step_into(state, left, right, moving, forward, reverse, touched, step,
                                 incoming, outgoing, transfer):
    """Keep incoming and outgoing sums separate until the conservative update."""
    for node in touched:
        for channel in range(state.shape[1]):
            incoming[node, channel] = 0.
            outgoing[node, channel] = 0.
    for index in range(len(moving)):
        face = moving[index]
        low, high = left[face], right[face]
        for channel in range(state.shape[1]):
            flux = step * (forward[index] * state[low, channel] - reverse[index] * state[high, channel])
            if transfer is not None:
                transfer[index, channel] = flux
            incoming[high, channel] += flux
            outgoing[low, channel] += flux
    for node in touched:
        for channel in range(state.shape[1]):
            state[node, channel] += incoming[node, channel] - outgoing[node, channel]


@njit(cache=True, nogil=True, parallel=True)
def apply_cut_vertical_step_parallel(state, left, right, moving, forward, reverse, touched, step, transfer,
                                     positions, incoming_faces, incoming_offsets, outgoing_faces, outgoing_offsets):
    """Calculate transfers per face, then update independent nodes in parallel."""
    for index in prange(len(moving)):
        face = moving[index]
        low, high = left[face], right[face]
        for channel in range(state.shape[1]):
            transfer[index, channel] = step * (forward[index] * state[low, channel]
                                              - reverse[index] * state[high, channel])
    for index in prange(len(touched)):
        node = touched[index]
        in_mass = in_cold = in_momentum = 0.
        out_mass = out_cold = out_momentum = 0.
        for j in range(incoming_offsets[node], incoming_offsets[node+1]):
            slot = positions[incoming_faces[j]]
            if slot >= 0:
                in_mass += transfer[slot, 0]
                in_cold += transfer[slot, 1]
                in_momentum += transfer[slot, 2]
        for j in range(outgoing_offsets[node], outgoing_offsets[node+1]):
            slot = positions[outgoing_faces[j]]
            if slot >= 0:
                out_mass += transfer[slot, 0]
                out_cold += transfer[slot, 1]
                out_momentum += transfer[slot, 2]
        state[node, 0] += in_mass - out_mass
        state[node, 1] += in_cold - out_cold
        state[node, 2] += in_momentum - out_momentum


@njit(cache=True, nogil=True)
def cut_bridge_transfer(state, left, right, positive, negative, step, transfer):
    """Read the old interface state before the carrier stencil overwrites its destination."""
    for face in range(len(left)):
        a, b = positive[face, 0], negative[face, 0]
        for channel in range(state.shape[1]):
            transfer[face, channel] = step * (a * state[left[face], channel] - b * state[right[face], channel])


@njit(cache=True, nogil=True)
def apply_cut_bridge_transfer(state, left, right, transfer):
    """Apply the left and right scatter passes in their existing order."""
    for face in range(len(left)):
        for channel in range(state.shape[1]):
            state[left[face], channel] += -transfer[face, channel]
    for face in range(len(right)):
        for channel in range(state.shape[1]):
            state[right[face], channel] += transfer[face, channel]


@njit(cache=True, nogil=True)
def integrate_cut_step(integral, before, after, dt):
    """Accumulate the same trapezoidal cell means without full-size temporaries."""
    half_step = .5 * dt
    for i in range(len(integral)):
        for j in range(integral.shape[1]):
            integral[i, j] += half_step * (before[i, j] + after[i, j])

@njit(cache=True, nogil=True)
def cut_momentum_cells(stored, occupied, density, valid, ambient_density, volume, length_m, dt, limit, gravity):
    """Update active cells and retain the vectors for the original momentum ledger."""
    slip = np.zeros_like(stored)
    inertia = np.empty(len(stored))
    acceleration = np.empty(len(stored))
    damping = np.empty(len(stored))
    capped = np.empty(len(stored))
    active = sample = 0
    drag_scale = 4. * dt / length_m
    for cell in range(len(stored)):
        occupied_here = occupied[cell]
        if not occupied_here and stored[cell] == 0.:
            continue
        rho = ambient_density
        if occupied_here:
            if valid[sample] and density[sample] > 0.:
                rho = density[sample]
            sample += 1
        effective_density = max(rho, ambient_density)
        mass = effective_density * volume[cell]
        force = gravity * (ambient_density - rho) / effective_density
        accelerated = stored[cell] / mass + dt * force
        updated = 2. * accelerated / (1. + np.sqrt(1. + drag_scale * abs(accelerated)))
        velocity = min(max(updated, -limit), limit)
        slip[cell] = velocity
        stored[cell] = mass * velocity
        inertia[active] = mass
        acceleration[active] = force
        damping[active] = accelerated - updated
        capped[active] = updated - velocity
        active += 1
    return slip, inertia[:active], acceleration[:active], damping[:active], capped[:active]
