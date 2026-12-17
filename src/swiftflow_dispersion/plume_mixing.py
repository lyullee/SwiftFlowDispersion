"""Grid-scale development of vertical scalar diffusivity after jet handoff."""

import math
from numba import njit


# Hassid (1983), neutral surface-layer scalar transport. The base flow
# uses a turbulent Schmidt number of one.
NEUTRAL_SCALAR_SCHMIDT = .7
# Large-Ri flux Richardson number used as a stable-mixing scale.
STABLE_FLUX_RICHARDSON = .2


@njit(cache=True, nogil=True)
def _stable_fraction(difference, shear, gravity_over_depth, ambient_density):
    if difference <= 0.:
        return 1.
    stable = gravity_over_depth * difference / ambient_density
    numerator = NEUTRAL_SCALAR_SCHMIDT * STABLE_FLUX_RICHARDSON * shear
    return numerator / (numerator + stable)


@njit(cache=True, nogil=True)
def advance_vertical_enhancement(state, face_rate, shear_squared, density, ambient_density, dz, dt,
                                 density_limited):
    """Exchange tracers with an optional local stability limit on the extra mixing."""
    result = state.copy()
    nz, ny, nx, channels = state.shape
    gravity_over_depth = 9.80665 / dz
    for k in range(nz - 1):
        for j in range(ny):
            for i in range(nx):
                rate = face_rate[k, j, i]
                lower, upper = state[k, j, i], state[k + 1, j, i]
                if rate == 0. or (lower[0] == 0. and upper[0] == 0.
                                  and lower[1] == 0. and upper[1] == 0.):
                    continue
                if density_limited and density is not None and shear_squared is not None:
                    difference = density[k, j, i] - density[k + 1, j, i]
                    rate *= _stable_fraction(difference, shear_squared[k, j, i],
                                             gravity_over_depth, ambient_density)
                # At most two faces can remove tracer from any given cell.
                share = min(dt * rate, .5)
                for channel in range(channels):
                    flux = share * (lower[channel] - upper[channel])
                    result[k, j, i, channel] -= flux
                    result[k + 1, j, i, channel] += flux
    return result


@njit(cache=True, nogil=True)
def advance_developing_mixing(state, face_rate, relaxation_rate, dt, immature_channel, scale_by_column=False,
                              dz=1., density=None, shear_squared=None, ambient_density=1.):
    """Exchange mass, cold enthalpy and the remaining undeveloped mass."""
    result = state.copy()
    nz, ny, nx, _ = state.shape
    for k in range(nz - 1):
        for j in range(ny):
            for i in range(nx):
                lower, upper = state[k, j, i], state[k + 1, j, i]
                mass = lower[0] + upper[0]
                rate = face_rate[k, j, i]
                if mass <= 0. or rate == 0.:
                    continue
                maturity = min(1., max(0., 1. - (lower[immature_channel] + upper[immature_channel]) / mass))
                scale = dt * rate * maturity
                if density is not None and shear_squared is not None:
                    difference = density[k, j, i] - density[k + 1, j, i]
                    scale *= _stable_fraction(difference, shear_squared[k, j, i], 9.80665 / dz, ambient_density)
                for channel in (0, 1, immature_channel):
                    flux = scale * (lower[channel] - upper[channel])
                    result[k, j, i, channel] -= flux
                    result[k + 1, j, i, channel] += flux
    for j in range(ny):
        for i in range(nx):
            thickness_sq = 1.
            if scale_by_column:
                # Two passes avoid cancellation for a thin, elevated plume.
                total_mass = 0.
                weighted_center = 0.
                for k in range(nz):
                    mass = result[k, j, i, 0]
                    total_mass += mass
                    weighted_center += mass * k
                if total_mass <= 0.:
                    continue
                center = weighted_center / total_mass
                second_moment = 0.
                for k in range(nz):
                    second_moment += result[k, j, i, 0] * (k - center)**2
                # Include the second moment of a uniform cell.
                thickness_sq = dz**2 * (second_moment / total_mass + 1. / 12.)
            for k in range(nz):
                immature = result[k, j, i, immature_channel]
                if immature:
                    result[k, j, i, immature_channel] = immature * math.exp(
                        -dt * relaxation_rate[k, j, i] / thickness_sq)
    return result
