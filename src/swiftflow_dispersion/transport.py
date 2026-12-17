"""Conservative first-order upwind transport on Cartesian cells."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class CartesianGrid:
    """Grid size and spacing in x, y, z order; field arrays use z, y, x."""

    cells: tuple[int, int, int]
    spacing_m: tuple[float, float, float]

    def __post_init__(self):
        if len(self.cells) != 3 or any(
            not isinstance(count, Integral) or count <= 0 for count in self.cells
        ):
            raise ValueError("cells must contain three positive integer counts")
        spacing = np.asarray(self.spacing_m, dtype=float)
        if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
            raise ValueError("spacing_m must contain three finite positive widths")

    @property
    def centers_xyz_m(self):
        return tuple(
            width * (np.arange(count, dtype=float) + 0.5)
            for count, width in zip(self.cells, self.spacing_m)
        )


@dataclass(frozen=True)
class TransportResult:
    concentration_kg_m3: np.ndarray
    time_bounds_s: np.ndarray
    centers_xyz_m: tuple[np.ndarray, np.ndarray, np.ndarray]
    emitted_kg: float
    retained_kg: float
    exited_kg: float

    @property
    def balance_error_kg(self):
        return self.emitted_kg - self.retained_kg - self.exited_kg


@dataclass(frozen=True)
class ReleaseHistory:
    """Piecewise-constant source rate between successive simulation times."""

    edges_s: tuple[float, ...]
    rates_kg_s: tuple[float, ...]

    def __post_init__(self):
        edges = np.asarray(self.edges_s, dtype=float)
        rates = np.asarray(self.rates_kg_s, dtype=float)
        if (edges.ndim != 1 or edges.size == 0 or rates.shape != (edges.size - 1,)
                or not np.isfinite(edges).all() or not np.isfinite(rates).all()
                or edges[0] < 0 or np.any(np.diff(edges) <= 0) or np.any(rates < 0)):
            raise ValueError("Invalid release intervals or rates")
        object.__setattr__(self, "edges_s", tuple(edges))
        object.__setattr__(self, "rates_kg_s", tuple(rates))

    @property
    def supplied_mass_kg(self):
        return float(np.dot(np.diff(self.edges_s), self.rates_kg_s))


def _advance(mass, fractions):
    """Transfer mass to adjacent cells with zero external inflow concentration."""
    advanced = mass * (1.0 - np.abs(fractions).sum())
    exited = 0.0
    for axis, fraction in zip((2, 1, 0), fractions):
        if not fraction:
            continue
        cells = np.moveaxis(mass, axis, 0)
        updated = np.moveaxis(advanced, axis, 0)
        if fraction > 0:
            updated[1:] += fraction * cells[:-1]
            exited += fraction * cells[-1].sum()
        else:
            updated[:-1] -= fraction * cells[1:]
            exited -= fraction * cells[0].sum()
    return advanced, exited


def run_uniform_wind(
    grid: CartesianGrid,
    *,
    wind_xyz_m_s,
    source_cell_xyz,
    rate_kg_s: float,
    release_end_s: float,
    duration_s: float,
    output_interval_s: float,
    max_step_s: float,
) -> TransportResult:
    """Return interval-mean passive mass concentration with clean inflow.

    Source mass is inserted at the end of each substep. Output averages
    integrate the linearly reconstructed concentration between step endpoints.
    """
    wind = np.asarray(wind_xyz_m_s, dtype=float)
    if wind.shape != (3,) or not np.isfinite(wind).all():
        raise ValueError("wind must contain three finite components")
    rates = wind / np.asarray(grid.spacing_m, dtype=float)
    return _run(grid, lambda mass, dt: _advance(mass, rates * dt), np.abs(rates).sum(),
                source_cell_xyz, rate_kg_s, release_end_s, duration_s, output_interval_s, max_step_s)


def run_face_wind(grid, wind, solid, *, source_cell_xyz, duration_s, output_interval_s, max_step_s,
                  rate_kg_s=None, release_end_s=None, diffusivity_xyz_m2_s=None, release_history=None,
                  compile_flux=False, advection="upwind"):
    """Transport a scalar with optional directional Fickian mixing.

    Each diffusivity component may be a scalar or a cell array in z,y,x
    order. Diffusive flux is zero across solid and exterior faces.
    """
    step, max_rate = face_transport_operator(grid, wind, solid, diffusivity_xyz_m2_s,
                                             compile_flux=compile_flux, advection=advection)
    result = _run(grid, step, max_rate, source_cell_xyz, rate_kg_s, release_end_s,
                  duration_s, output_interval_s, max_step_s, solid=solid,
                  release_history=release_history, geometry=wind.geometry)
    result.concentration_kg_m3[:, solid] = np.nan
    return result


def run_face_wind_history(grid, wind_periods, solid, *, source_cell_xyz, duration_s,
                          output_interval_s, max_step_s, release_history, compile_flux=False,
                          source_footprint=None, advection="upwind"):
    """Transport a scalar with piecewise-constant wind and mixing.

    Each period is (end time in seconds, FaceWind, diffusivity x/y/z).
    Periods begin at time zero and must cover the whole run.
    """
    ends = np.asarray([period[0] for period in wind_periods], dtype=float)
    if (not len(ends) or not np.isfinite(ends).all() or ends[0] <= 0
            or np.any(np.diff(ends) <= 0) or ends[-1] < duration_s):
        raise ValueError("Wind periods must be increasing and cover the run")
    geometry = wind_periods[0][1].geometry
    if any(wind.geometry is not geometry for _, wind, _ in wind_periods):
        raise ValueError("The wind history must share the same cut-cell geometry")
    operators, rates = zip(*(face_transport_operator(grid, wind, solid, diffusion,
                                                     compile_flux=compile_flux, advection=advection)
                             for _, wind, diffusion in wind_periods), strict=True)
    result = _run(grid, operators[0], max(rates), source_cell_xyz, None, None,
                  duration_s, output_interval_s, max_step_s, solid=solid,
                  release_history=release_history, wind_schedule=(ends, operators, rates),
                  source_footprint=source_footprint, geometry=geometry)
    result.concentration_kg_m3[:, solid] = np.nan
    return result


def _diffusion_conductance(coefficient, obstacle, width, axis):
    diffusion = np.asarray(coefficient, dtype=float)
    shape = np.moveaxis(obstacle, 0, axis).shape
    if diffusion.ndim not in (0, 3) or (diffusion.ndim == 3 and diffusion.shape != shape):
        raise ValueError("Diffusivity must be scalar or match the cell shape")
    if not np.isfinite(diffusion).all() or np.any(diffusion < 0):
        raise ValueError("Diffusivity must be finite and nonnegative")
    if not np.any(diffusion):
        return None
    if diffusion.ndim == 0:
        conductance = np.full(obstacle[:-1].shape, diffusion / width**2)
    else:
        along = np.moveaxis(diffusion, axis, 0)
        a, b = along[:-1], along[1:]
        low, high = np.minimum(a, b), np.maximum(a, b)
        ratio = np.divide(low, high, out=np.zeros_like(low), where=high > 0)
        conductance = (low / (0.5 + 0.5 * ratio)) / width**2
    conductance[obstacle[:-1] | obstacle[1:]] = 0
    return conductance


def face_exchange_rates(grid, wind, solid, diffusivity_xyz_m2_s):
    """Return the six directional jump rates and total outward rate."""
    shape = grid.cells[::-1]
    if solid.shape != shape or solid.dtype != np.bool_:
        raise ValueError("Expected a Boolean solid mask")
    out_rate = np.zeros(shape)
    faces = []
    mixing = (0., 0., 0.) if diffusivity_xyz_m2_s is None else diffusivity_xyz_m2_s
    if len(mixing) != 3:
        raise ValueError("Expected x,y,z diffusivity components")
    geometry = wind.geometry
    if geometry is not None and not np.array_equal(geometry.solid, solid):
        raise ValueError("Solid mask must match the cut-cell volumes")
    for component, (face, width, axis, coefficient) in enumerate(
            zip((wind.u, wind.v, wind.w), grid.spacing_m, (2, 1, 0), mixing)):
        moving = np.moveaxis(face, axis, 0) / width
        obstacle = np.moveaxis(solid, axis, 0)
        if moving.shape != (obstacle.shape[0] + 1, *obstacle.shape[1:]) or not np.isfinite(moving).all():
            raise ValueError("Invalid face velocity shape or values")
        if (np.any(moving[1:-1][obstacle[:-1] | obstacle[1:]]) or
                np.any(moving[0][obstacle[0]]) or np.any(moving[-1][obstacle[-1]])):
            raise ValueError("Nonzero flux at a solid face")
        positive, negative = np.maximum(moving, 0), np.maximum(-moving, 0)
        conductance = _diffusion_conductance(coefficient, obstacle, width, axis)
        if conductance is not None:
            if geometry is not None:
                conductance = conductance * np.moveaxis(geometry.open_xyz[component], axis, 0)[1:-1]
            positive[1:-1] += conductance
            negative[1:-1] += conductance
        if geometry is not None:
            fraction = np.moveaxis(geometry.fluid_fraction, axis, 0)
            inverse = np.divide(1., fraction, out=np.zeros_like(fraction), where=fraction > 0.)
            positive[1:] *= inverse
            negative[:-1] *= inverse
        faces.append((axis, positive, negative))
        np.moveaxis(out_rate, axis, 0)[:] += positive[1:] + negative[:-1]
    return faces, out_rate


def _stratified_advection_profile(out_rate, coefficients):
    """Pack planar rates for purely horizontal one-way flux per direction."""
    xp, xn, yp, yn, zp, zn = coefficients
    rates = (out_rate, xp, xn, yp, yn)
    if zp.any() or zn.any() or any(not np.all(field == field[:, :1, :1]) for field in rates):
        return None
    if np.any((xp[:, 0, 0] > 0) & (xn[:, 0, 0] > 0)) or np.any((yp[:, 0, 0] > 0) & (yn[:, 0, 0] > 0)):
        return None
    return np.stack([field[:, 0, 0] for field in rates], axis=1)


def _broadcast_advection_profile(grid, wind, solid, diffusivity):
    """Read a compact horizontal wind without building dense exchange rates."""
    if diffusivity is not None and (len(diffusivity) != 3 or any(np.ndim(v) or v != 0. for v in diffusivity)):
        return None
    nx, ny, nz = grid.cells
    if (wind.u.shape != (nz, ny, nx + 1) or wind.v.shape != (nz, ny + 1, nx)
            or wind.w.shape != (nz + 1, ny, nx) or solid.shape != (nz, ny, nx)
            or solid.dtype != np.bool_ or wind.u.strides[1:] != (0, 0) or wind.v.strides[1:] != (0, 0)
            or wind.w.strides != (0, 0, 0) or wind.w[0, 0, 0] != 0. or solid.any()):
        return None
    x = wind.u[:, 0, 0] / grid.spacing_m[0]
    y = wind.v[:, 0, 0] / grid.spacing_m[1]
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return None
    xp, xn = np.maximum(x, 0.), np.maximum(-x, 0.)
    yp, yn = np.maximum(y, 0.), np.maximum(-y, 0.)
    outward = np.asarray(xp + xn, dtype=float)
    outward += yp + yn
    return np.column_stack((outward, xp, xn, yp, yn))


def face_transport_operator(grid, wind, solid, diffusivity_xyz_m2_s, *, compile_flux=False,
                            advection="upwind", parallel_flux=False, implicit_vertical_diffusion=False,
                            implicit_diffusion_axes=""):
    """Return the conservative exchange operator and explicit step rate.

    Stratified remapping translates an open layer under a spatially uniform
    horizontal wind. Other fields fall back to conservative face exchange.
    """
    use_remap = advection in ("stratified_remap", "stratified_remap_linear")
    if advection not in ("upwind", "muscl") and not use_remap:
        raise ValueError("Advection must be upwind, muscl, stratified_remap or stratified_remap_linear")
    if use_remap and not compile_flux:
        raise ValueError("Stratified remapping requires compiled transport")
    if not isinstance(implicit_diffusion_axes, str) or set(implicit_diffusion_axes) - set("xyz"):
        raise ValueError("Implicit diffusion axes must be a string of x, y, z")
    axes = set(implicit_diffusion_axes)
    if implicit_vertical_diffusion:
        axes.add("z")
    if wind.geometry is not None and (axes or advection != "upwind"):
        raise ValueError("Cut cells use explicit diffusive fluxes and first-order upwind transport")
    if axes and not compile_flux:
        raise ValueError("Implicit diffusion requires compiled transport")
    implicit_faces = []
    if axes and diffusivity_xyz_m2_s is not None:
        explicit = list(diffusivity_xyz_m2_s)
        if len(explicit) != 3:
            raise ValueError("Expected x,y,z diffusivity components")
        for component, label in enumerate("xyz"):
            if label in axes:
                axis = 2 - component
                obstacle = np.moveaxis(solid, axis, 0)
                internal = _diffusion_conductance(explicit[component], obstacle, grid.spacing_m[component], axis)
                if internal is not None:
                    rates = np.zeros((obstacle.shape[0] + 1, *obstacle.shape[1:]))
                    rates[1:-1] = internal
                    implicit_faces.append((axis, rates))
                explicit[component] = 0.
        diffusivity_xyz_m2_s = explicit
    layer_profile = (_broadcast_advection_profile(grid, wind, solid, diffusivity_xyz_m2_s)
                     if wind.geometry is None and compile_flux
                     and (use_remap or parallel_flux and advection == "upwind") else None)
    if layer_profile is None:
        faces, out_rate = face_exchange_rates(grid, wind, solid, diffusivity_xyz_m2_s)
        maximum_rate = float(out_rate.max())
        if compile_flux or advection == "muscl":
            coefficients = tuple(np.ascontiguousarray(np.moveaxis(rate, 0, axis))
                                 for axis, positive, negative in faces for rate in (positive, negative))
        if compile_flux and (use_remap and not solid.any() or parallel_flux and advection == "upwind"):
            layer_profile = _stratified_advection_profile(out_rate, coefficients)
    else:
        maximum_rate = float(layer_profile[:, 0].max())

    if implicit_faces:
        from .fast_flux import diffuse_vertical, diffuse_vertical_parallel

        diffuse = diffuse_vertical_parallel if parallel_flux else diffuse_vertical
        elimination = np.empty(solid.shape)

        def apply_diffusion(updated, dt):
            for axis, rates in implicit_faces:
                diffuse(np.moveaxis(updated, axis, 0), rates, dt, np.moveaxis(elimination, axis, 0))

    if use_remap and layer_profile is not None:
        from .fast_flux import remap_stratified, remap_stratified_parallel

        remap = remap_stratified_parallel if parallel_flux else remap_stratified
        linear = advection == "stratified_remap_linear"

        def explicit_step(state, dt):
            return remap(state, dt, layer_profile, linear)

    elif advection == "muscl":
        from .fast_flux import exchange_muscl

        courant_rates = tuple(np.ascontiguousarray(velocity / width)
                              for velocity, width in zip((wind.u, wind.v, wind.w), grid.spacing_m, strict=True))

        def explicit_step(state, dt):
            return exchange_muscl(state, dt, solid, *coefficients, *courant_rates)
    elif compile_flux:
        from .fast_flux import advect_stratified_parallel, exchange, exchange_parallel

        advance = exchange_parallel if parallel_flux else exchange
        def explicit_step(state, dt):
            if layer_profile is not None:
                return advect_stratified_parallel(state, dt, layer_profile)
            return advance(state, dt, out_rate, *coefficients)

    if compile_flux or advection == "muscl":
        def compiled_step(mass, dt, substeps=1):
            scalar = mass.ndim == 3
            step_s = dt / substeps
            updated, exited = explicit_step(mass[..., None] if scalar else mass, step_s)
            for _ in range(1, substeps):
                updated, lost = explicit_step(updated, step_s)
                exited += lost
            if implicit_faces:
                apply_diffusion(updated, dt)
            return (updated[..., 0], exited[0]) if scalar else (updated, exited)

        # The remap transfers any integral shift as well as fractional overlaps.
        return compiled_step, 0. if use_remap and layer_profile is not None else maximum_rate

    def step(mass, dt):
        suffix = (None,) if mass.ndim == 4 else ()
        broadcast = (..., *suffix)
        updated = mass * (1 - dt * out_rate[broadcast])
        exited = np.zeros(mass.shape[-1]) if suffix else 0.0
        for axis, positive, negative in faces:
            values = np.moveaxis(mass, axis, 0)
            destination = np.moveaxis(updated, axis, 0)
            destination[1:] += dt * positive[1:-1][broadcast] * values[:-1]
            destination[:-1] += dt * negative[1:-1][broadcast] * values[1:]
            boundary = positive[-1][broadcast] * values[-1] + negative[0][broadcast] * values[0]
            exited += dt * boundary.sum(axis=(0, 1))
        return updated, exited

    return step, float(out_rate.max())


def _run(grid, step, courant_rate, source_cell_xyz, rate_kg_s, release_end_s,
         duration_s, output_interval_s, max_step_s, *, solid=None, release_history=None,
         wind_schedule=None, source_footprint=None, geometry=None):
    settings = [duration_s, output_interval_s, max_step_s]
    if not np.isfinite(settings).all() or min(settings) <= 0:
        raise ValueError("Invalid duration or step")
    if release_history is None:
        if (rate_kg_s is None or release_end_s is None or not np.isfinite([rate_kg_s, release_end_s]).all()
                or rate_kg_s < 0 or not 0 <= release_end_s <= duration_s):
            raise ValueError("Invalid constant source")
        release_history = (ReleaseHistory((0., release_end_s), (rate_kg_s,))
                           if release_end_s > 0 else ReleaseHistory((0.,), ()))
    elif rate_kg_s is not None or release_end_s is not None:
        raise ValueError("Supply either a release history or a constant source")
    if release_history.edges_s[-1] > duration_s:
        raise ValueError("Release history extends beyond the simulation")
    footprint = [(source_cell_xyz, 1.)] if source_footprint is None else list(source_footprint)
    source_cells = []
    for cell, fraction in footprint:
        if (len(cell) != 3 or any(not isinstance(i, Integral) or not 0 <= i < n
                                  for i, n in zip(cell, grid.cells, strict=True))
                or not np.isfinite(fraction) or fraction < 0):
            raise ValueError("Source footprint needs finite nonnegative weights in valid cells")
        source_zyx = tuple(reversed(cell))
        if solid is not None and solid[source_zyx]:
            raise ValueError("Source must be in fluid")
        source_cells.append((source_zyx, fraction))
    if not np.isclose(sum(weight for _, weight in source_cells), 1., atol=1e-12, rtol=0):
        raise ValueError("Source footprint weights must sum to one")
    spacing = np.asarray(grid.spacing_m, dtype=float)
    max_step = min(max_step_s, 0.8 / courant_rate) if courant_rate else max_step_s
    volume = float(np.prod(spacing))
    if geometry is not None:
        volume = np.where(geometry.solid, 1., geometry.fluid_fraction * volume)
    endpoints = np.append(np.arange(output_interval_s, duration_s, output_interval_s), duration_s)
    starts = np.insert(endpoints[:-1], 0, 0.0)
    mass = np.zeros(grid.cells[::-1], dtype=float)
    frames = np.empty((len(endpoints), *mass.shape), dtype=float)
    emitted = 0.0
    exited = 0.0
    source_edges = np.asarray(release_history.edges_s)
    for frame, (start, end) in enumerate(zip(starts, endpoints)):
        integral = np.zeros_like(mass)
        time = start
        while time < end:
            next_time = min(time + max_step, end)
            current_step = step
            if wind_schedule is not None:
                wind_ends, wind_steps, wind_rates = wind_schedule
                wind_index = int(np.searchsorted(wind_ends, time, side="right"))
                local_rate = wind_rates[wind_index]
                local_step = min(max_step_s, 0.8 / local_rate) if local_rate else max_step_s
                next_time = min(end, time + local_step, wind_ends[wind_index])
                current_step = wind_steps[wind_index]
            segment_end = int(np.searchsorted(source_edges, time, side="right"))
            if segment_end < len(source_edges):
                next_time = min(next_time, source_edges[segment_end])
            dt = next_time - time
            if dt <= 0:
                raise ValueError("step is below time precision")
            next_mass, lost = current_step(mass, dt)
            injected = (release_history.rates_kg_s[segment_end - 1] * dt
                        if 0 < segment_end < len(source_edges) else 0.0)
            for source_zyx, fraction in source_cells:
                next_mass[source_zyx] += injected * fraction
            integral += (0.5 * dt) * (mass + next_mass)
            mass = next_mass
            emitted += injected
            exited += lost
            time = next_time
        frames[frame] = integral / (volume * (end - start))
    return TransportResult(
        frames, np.column_stack([starts, endpoints]), grid.centers_xyz_m,
        emitted, float(mass.sum()), float(exited),
    )
