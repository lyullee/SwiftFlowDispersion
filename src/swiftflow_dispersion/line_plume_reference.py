"""Two-dimensional Boussinesq momentum reference for controlled line plumes.

The computational z axis follows the dense plume downward. Pressure is
kinematic and relative to the ambient hydrostatic solution. Native face
velocities persist between steps. This model is a verification tool for
fluids with small relative density differences and a spanwise line source.
"""

from dataclasses import dataclass

import numpy as np
from scipy.fft import dct, dst, idct, idst


@dataclass(frozen=True)
class LinePlumeResult:
    x_m: np.ndarray
    z_m: np.ndarray
    horizontal_m_s: np.ndarray
    vertical_m_s: np.ndarray
    buoyancy_m_s2: np.ndarray
    buoyancy_injected_m3_s2: float
    buoyancy_exited_m3_s2: float
    buoyancy_retained_m3_s2: float
    maximum_divergence_s: float
    steps: int


def line_pressure_projection(shape, width, *, wall, enclosed_sides=False):
    """Prepare a MAC projection with an inlet and open far boundaries.

    Pressure gradient correction vanishes at the inlet and at the solid
    side wall. Ambient perturbation pressure is fixed at open faces.
    """
    nz, nx = shape
    kz = (np.arange(nz) + .5) * np.pi / nz
    offset = 0. if enclosed_sides else (.5 if wall else 1.)
    kx = (np.arange(nx) + offset) * np.pi / nx
    eigenvalue = 4. * (np.sin(kz[:, None]/2.)**2 + np.sin(kx[None, :]/2.)**2) / width**2
    if enclosed_sides:
        transform, inverse, family = dct, idct, 2
    elif wall:
        transform, inverse, family = dct, idct, 4
    else:
        transform, inverse, family = dst, idst, 2

    def project(u, w):
        divergence = (np.diff(u, axis=1) + np.diff(w, axis=0)) / width
        modes = transform(dct(-divergence, type=4, axis=0, norm="ortho"),
                          type=family, axis=1, norm="ortho")
        potential = idct(inverse(modes / eigenvalue, type=family, axis=1, norm="ortho"),
                         type=4, axis=0, norm="ortho")
        u[:, 1:-1] -= np.diff(potential, axis=1) / width
        w[1:-1] -= np.diff(potential, axis=0) / width
        if not wall and not enclosed_sides:
            u[:, 0] -= 2. * potential[:, 0] / width
        if not enclosed_sides:
            u[:, -1] += 2. * potential[:, -1] / width
        w[-1] += 2. * potential[-1] / width
        return float(np.max(abs((np.diff(u, axis=1) + np.diff(w, axis=0))/width)))

    return project


def _convect(center, left, right, lower, upper, u, w, viscosity, width):
    """Upwind momentum on face-centred dual cells and diffuse it explicitly."""
    adv_x = np.maximum(u, 0.)*(center-left) + np.minimum(u, 0.)*(right-center)
    adv_z = np.maximum(w, 0.)*(center-lower) + np.minimum(w, 0.)*(upper-center)
    laplacian = left + right + lower + upper - 4.*center
    return -(adv_x+adv_z)/width + viscosity*laplacian/width**2


def _advance_momentum(u, w, b, dt, dx, viscosity, wall, enclosed_sides, inlet_momentum_acceleration):
    u_core, w_core = u[:, 1:-1], w[1:-1]
    w_on_u = .25 * (w[:-1, :-1]+w[:-1, 1:]+w[1:, :-1]+w[1:, 1:])
    u_on_w = .25 * (u[:-1, :-1]+u[:-1, 1:]+u[1:, :-1]+u[1:, 1:])
    du = _convect(u_core, u[:, :-2], u[:, 2:],
                  np.vstack((-u_core[:1], u_core[:-1])), np.vstack((u_core[1:], u_core[-1:])),
                  u_core, w_on_u, viscosity, dx)
    dw = _convect(w_core,
                  np.column_stack(((-1. if wall or enclosed_sides else 1.)*w_core[:, :1], w_core[:, :-1])),
                  np.column_stack((w_core[:, 1:], (-1. if enclosed_sides else 1.)*w_core[:, -1:])),
                  w[:-2], w[2:], u_on_w, w_core, viscosity, dx)
    u_core += dt*du
    w_core += dt*(dw+.5*(b[:-1]+b[1:]))
    w_core[0] += dt*inlet_momentum_acceleration
    if not wall and not enclosed_sides:
        u[:, 0] = u[:, 1]
    if not enclosed_sides:
        u[:, -1] = u[:, -2]
    w[-1] = w[-2]


def _advance_buoyancy(b, u, w, feed, diffusivity, width, dt):
    west = np.pad(b, ((0, 0), (1, 0)))
    east = np.pad(b, ((0, 0), (0, 1)))
    above = np.vstack((feed, b))
    below = np.vstack((b, np.zeros_like(feed)))
    fx = np.where(u >= 0., west, east)*u
    fz = np.where(w >= 0., above, below)*w
    fx[:, 1:-1] -= diffusivity*np.diff(b, axis=1)/width
    fz[1:-1] -= diffusivity*np.diff(b, axis=0)/width
    entered = float(fz[0].sum()*width*dt)
    lost = float((fx[:, -1].sum()-fx[:, 0].sum()+fz[-1].sum())*width*dt)
    return b-dt/width*(np.diff(fx, axis=1)+np.diff(fz, axis=0)), entered, lost


def run_line_plume(*, width, domain_x_m, domain_z_m, source_width_m, volume_flux_m2_s,
                   source_buoyancy_m_s2, wall, duration_s, average_start_s,
                   viscosity_m2_s=1e-6, diffusivity_m2_s=1e-9,
                   preserve_inlet_momentum=False, initial_disturbance_fraction=0., enclosed_sides=False):
    """Integrate momentum and buoyancy, then average over the fixed time window."""
    positive_values = (width, domain_x_m, domain_z_m, source_width_m, duration_s)
    all_values = (*positive_values, volume_flux_m2_s, source_buoyancy_m_s2,
                  average_start_s, viscosity_m2_s, diffusivity_m2_s, initial_disturbance_fraction)
    if (not np.isfinite(all_values).all() or min(positive_values) <= 0. or
            min(all_values) < 0. or average_start_s >= duration_s or source_width_m > domain_x_m):
        raise ValueError("Invalid line-plume geometry, source or averaging window")
    nx, nz = round(domain_x_m/width), round(domain_z_m/width)
    if min(nx, nz) < 2 or not np.allclose(np.array((nx, nz))*width, (domain_x_m, domain_z_m)):
        raise ValueError("The domain must contain whole cells in both directions")
    u, w = np.zeros((nz, nx+1)), np.zeros((nz+1, nx))
    edges = width*np.arange(nx+1)
    left = 0. if wall else (domain_x_m-source_width_m)/2.
    opening = np.maximum(0., np.minimum(edges[1:], left+source_width_m)-np.maximum(edges[:-1], left))
    inlet_speed = volume_flux_m2_s/source_width_m
    w[0] = inlet_speed*opening/width
    # Recover the inlet convective momentum lost when a partially open face
    # is represented by its full-face mean speed. The first dual cell receives
    # only the deficit. A resolved inlet face receives no correction.
    momentum_deficit = (w[0]*(inlet_speed-w[0]) if preserve_inlet_momentum else np.zeros(nx))
    if initial_disturbance_fraction and inlet_speed:
        x_face = (edges-left-source_width_m/2.)/(3.*width)
        z_cell = (np.arange(nz)+.5)/3.
        u[:, 1:-1] = (initial_disturbance_fraction*inlet_speed*(z_cell[:, None]-1.)
                       * np.exp(-x_face[None, 1:-1]**2-(z_cell[:, None]-1.)**2))
    feed = np.full(nx, source_buoyancy_m_s2)
    b = np.zeros((nz, nx))
    project = line_pressure_projection(b.shape,width,wall=wall,enclosed_sides=enclosed_sides)
    divergence = project(u,w)
    sum_u, sum_w, sum_b = (np.zeros_like(field) for field in (u,w,b))
    time = entered = exited = 0.
    count = 0
    while time < duration_s:
        rate = ((np.max(abs(u)) + np.max(abs(w)))/width
                + 4.*max(viscosity_m2_s, diffusivity_m2_s)/width**2)
        step = min(.025, .45/rate) if rate else .025
        stop = min(duration_s, time+step)
        dt = stop-time
        _advance_momentum(u,w,b,dt,width,viscosity_m2_s,wall,enclosed_sides,momentum_deficit/width)
        divergence = max(divergence,project(u,w))
        b,b_in,b_out = _advance_buoyancy(b,u,w,feed,diffusivity_m2_s,width,dt)
        if not np.isfinite(b).all() or np.min(b)<-1e-10:
            raise RuntimeError("Unstable buoyancy update")
        entered += b_in
        exited += b_out
        weight = max(0.,stop-max(time,average_start_s))
        sum_u += weight*u
        sum_w += weight*w
        sum_b += weight*b
        time = stop
        count += 1
    seconds = duration_s-average_start_s
    x, z = (np.arange(nx)+.5)*width, (np.arange(nz)+.5)*width
    return LinePlumeResult(x,z,(sum_u[:,:-1]+sum_u[:,1:])/(2.*seconds),
                           (sum_w[:-1]+sum_w[1:])/(2.*seconds),sum_b/seconds,
                           entered,exited,float(b.sum()*width**2),divergence,count)

