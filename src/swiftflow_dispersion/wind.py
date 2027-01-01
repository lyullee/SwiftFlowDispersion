"""Cell-face wind projection on a Cartesian fluid/solid grid."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg

from .cut_geometry import CutCellGeometry


@dataclass(frozen=True)
class FaceWind:
    """Face-normal flux per full face area, ordered by physical axes."""

    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    geometry: CutCellGeometry | None = None

    def centered(self):
        return np.stack(((self.u[..., :-1] + self.u[..., 1:]) / 2,
                         (self.v[:, :-1] + self.v[:, 1:]) / 2,
                         (self.w[:-1] + self.w[1:]) / 2), axis=-1)


def rasterize_boxes(grid, boxes):
    """Classify solids by cell-center inclusion in ground-based boxes."""
    x, y, z = grid.centers_xyz_m
    solid = np.zeros(grid.cells[::-1], dtype=bool)
    for x0, y0, length, width, height in boxes:
        if not np.isfinite([x0, y0, length, width, height]).all() or min(length, width, height) <= 0:
            raise ValueError("Invalid obstacle box")
        solid |= ((x >= x0) & (x < x0 + length))[None, None, :] & (
            (y >= y0) & (y < y0 + width))[None, :, None] & (z < height)[:, None, None]
    return solid


def divergence(wind, spacing_xyz):
    return sum(np.diff(face, axis=axis) / width for face, axis, width in
               zip((wind.u, wind.v, wind.w), (2, 1, 0), spacing_xyz))


def inflow_field(grid, speed, from_deg, height, roughness, *, profile_only=False, height_offset_m=0.):
    """Neutral logarithmic profile in ENU, with meteorological 'from' angle."""
    if (not np.isfinite([speed, from_deg, height, roughness, height_offset_m]).all()
            or min(speed, height_offset_m) < 0 or min(height, roughness) <= 0):
        raise ValueError("Invalid wind profile")
    z = grid.centers_xyz_m[2] + height_offset_m
    magnitude = speed * np.log1p(z / roughness) / np.log1p(height / roughness)
    angle = np.deg2rad(from_deg)
    direction = -np.array([np.sin(angle), np.cos(angle), 0.0])
    direction[np.abs(direction) < 1e-14] = 0.0
    profile = magnitude[:, None] * direction
    return (profile if profile_only else np.broadcast_to(profile[:, None, None],
                                                         (*grid.cells[::-1], 3)).copy()), direction


def two_height_inflow_field(grid, lower, upper, roughness, *, profile_only=False, lower_turn=False):
    """Interpolate measured horizontal wind vectors in log-height coordinates.

    Each observation is (height in m, speed in m/s, meteorological from angle).
    Outside the observed heights, extend the nearest observation using the
    neutral boundary-layer profile. The wake seed uses the lower bearing.
    """
    samples = np.asarray([lower, upper], dtype=float)
    if samples.shape != (2, 3) or not np.isfinite(samples).all() or not np.isfinite(roughness):
        raise ValueError("Invalid two-height wind observations")
    heights, speeds, bearings = samples.T
    if not 0 < heights[0] < heights[1] or roughness <= 0 or np.any(speeds < 0):
        raise ValueError("Two-height wind data require ascending positive heights and nonnegative speeds")
    angles = np.radians(bearings)
    directions = -np.stack([np.sin(angles), np.cos(angles), np.zeros_like(angles)], axis=-1)
    directions[np.abs(directions) < 1e-14] = 0.
    velocity = speeds[:, None] * directions
    sample_heights = np.log1p(heights / roughness)
    z = np.log1p(grid.centers_xyz_m[2] / roughness)
    fraction = np.clip((z - sample_heights[0]) / np.diff(sample_heights)[0], 0., 1.)
    adjustment = z / np.clip(z, *sample_heights)
    profile = (1. - fraction[:, None]) * velocity[0] + fraction[:, None] * velocity[1]
    profile *= adjustment[:, None]
    if lower_turn:
        # Preserve the neutral speed extrapolation. Continue measured turning
        # in log height over at most one measured height interval.
        turning = (angles[1] - angles[0] + np.pi) % (2. * np.pi) - np.pi
        below = z < sample_heights[0]
        offset = np.clip((z[below] - sample_heights[0]) / np.diff(sample_heights)[0], -1., 0.)
        angle = angles[0] + offset * turning
        profile[below, :2] = -(speeds[0] * adjustment[below])[:, None] * np.column_stack(
            (np.sin(angle), np.cos(angle)),
        )
    ambient = profile if profile_only else np.broadcast_to(profile[:, None, None, :], (*grid.cells[::-1], 3)).copy()
    return ambient, directions[0]


def seed_velocity_deficit(grid, ambient, direction, boxes):
    """Exploratory wake seed with downstream recovery and lateral spreading.

    Uses broad, fixed dimensionless scales, with no fit to the six cases.
    This simple deficit does not prescribe a recirculation bubble.
    """
    return ambient * _wake_speed_fraction(grid, direction, boxes)[..., None]


def _box_wake_coordinates(x, y, direction, box, local_exit):
    x0, y0, length, width, _ = box
    dx, dy = direction[:2]
    cross_x, cross_y = -dy, dx
    xx = x[None, None, :] - (x0 + length / 2)
    yy = y[None, :, None] - (y0 + width / 2)
    lateral = cross_x * xx + cross_y * yy
    half_width = (abs(cross_x) * length + abs(cross_y) * width) / 2
    if local_exit and dx and dy:
        # At fixed crosswind offset, intersect the wind-parallel ray with
        # each downstream-facing side. The first exit ends the solid chord.
        ray = np.clip(lateral, -half_width, half_width)
        exit_x = (np.copysign(length / 2, dx) - ray * cross_x) / dx
        exit_y = (np.copysign(width / 2, dy) - ray * cross_y) / dy
        tail = np.minimum(exit_x, exit_y)
    else:
        tail = (abs(dx) * length + abs(dy) * width) / 2
    return dx * xx + dy * yy - tail, lateral, half_width


def _wake_speed_fraction(grid, direction, boxes, *, local_exit=False):
    """Compute the fraction of incident speed retained by the wake seed."""
    if not np.any(direction):
        return np.ones(grid.cells[::-1])
    x, y, z = grid.centers_xyz_m
    reduction = np.zeros(grid.cells[::-1])
    for box in boxes:
        height = box[4]
        downstream, lateral, half_width = _box_wake_coordinates(x, y, direction, box, local_exit)
        distance = np.maximum(downstream, 0)
        spread = half_width + 0.12 * distance
        vertical_spread = height / 2 + 0.08 * distance
        vertical = z[:, None, None] - height / 2
        wake = 0.65 * np.exp(-distance / (5 * height)
                             - 0.5 * (lateral / spread)**2
                             - 0.5 * (vertical / vertical_spread)**2)
        reduction = np.maximum(reduction, np.where(downstream >= 0, wake, 0))
    return 1 - reduction


def seed_recirculation(grid, ambient, direction, boxes):
    """Overlay a compact streamfunction-based wake roll before projection."""
    seeded = seed_velocity_deficit(grid, ambient, direction, boxes)
    if not np.any(direction):
        return seeded
    x, y, z = grid.centers_xyz_m
    lateral_direction = np.array([-direction[1], direction[0]])
    profile = ambient[:, 0, 0] @ direction
    for x0, y0, length, width, height in boxes:
        xx = x[None, None, :] - (x0 + length / 2)
        yy = y[None, :, None] - (y0 + width / 2)
        trailing_edge = (abs(direction[0]) * length + abs(direction[1]) * width) / 2
        lateral_width = (abs(lateral_direction[0]) * length + abs(lateral_direction[1]) * width) / 2
        roll_length = 3.5 * height
        roll_height = 1.25 * height
        s_raw = (direction[0] * xx + direction[1] * yy - trailing_edge) / roll_length
        s = np.clip(s_raw, 0, 1)
        eta = np.clip(z[:, None, None] / roll_height, 0, 1)
        lateral = (lateral_direction[0] * xx + lateral_direction[1] * yy) / lateral_width
        weight = np.exp(-0.5 * lateral**2) * ((s_raw > 0) & (s_raw < 1))
        # psi proportional to s*(1-s)^3 * eta*(1-eta)^2. Its curl
        # returns flow near ground and carries air forward above the roll.
        normalization = 27 / 256
        axial_shape = s * (1 - s)**3 / normalization
        axial_derivative = (1 - s)**2 * (1 - 4 * s) / (normalization * roll_length)
        vertical_shape = eta * (1 - eta)**2
        vertical_derivative = (1 - eta) * (1 - 3 * eta) / roll_height
        roof_speed = float(np.interp(height, z, profile))
        amplitude = 1.8 * roof_speed * roll_height
        seeded += (-amplitude * weight * axial_shape * vertical_derivative)[..., None] * direction
        seeded[..., 2] += amplitude * weight * axial_derivative * vertical_shape
    return seeded


def seed_separated_wake(grid, ambient, direction, boxes):
    """Seed a below-roof return flow with a deeper forward-flow layer above."""
    fraction = _wake_speed_fraction(grid, direction, boxes, local_exit=True)
    seeded = ambient * fraction[..., None]
    x, y, z = grid.centers_xyz_m
    profile = ambient[:, 0, 0] @ direction
    increment = np.zeros_like(ambient)
    overlap = np.zeros(grid.cells[::-1])
    for box in boxes:
        height = box[4]
        downstream, lateral_offset, half_width = _box_wake_coordinates(x, y, direction, box, local_exit=True)
        axial_distance = downstream / height

        # Ramp to the center of the bubble in one height and relax over
        # three heights. Zero derivatives at both ends avoid vertical spikes.
        phase = np.pi * np.where(axial_distance < 1,
                                 np.clip(axial_distance, 0, 1),
                                 np.clip((4 - axial_distance) / 3, 0, 1))
        axial = (1 - np.cos(phase)) / 2
        axial_slope = (np.pi / 2) * np.sin(phase) * np.where(axial_distance < 1, 1, -1/3)

        # The streamfunction peaks at roof height. The balancing side of
        # the circulation is twice as deep and at most half as fast.
        eta = z[:, None, None] / height
        phase = np.pi * np.where(eta < 1, eta, np.clip((3 - eta) / 2, 0, 1))
        vertical = (1 - np.cos(phase)) / 2
        vertical_slope = (np.pi / 2) * np.sin(phase) * np.where(eta < 1, 1, -1/2)
        lateral = np.exp(-0.5 * (lateral_offset / half_width)**2)
        speed = (2 / np.pi) * float(np.interp(height, z, profile))
        increment -= (speed * lateral * axial * vertical_slope)[..., None] * direction
        increment[..., 2] += speed * lateral * axial_slope * vertical
        overlap += lateral * ((axial_distance > 0) & (axial_distance < 4)) * (eta < 3)
    return seeded + increment / np.maximum(1, overlap)[..., None], fraction


def obstacle_wind(grid, solid, ambient, direction, boxes, *, wake_model="deficit", stratified=False, plan=None):
    """Build and project the selected obstacle wake on the fluid faces."""
    if wake_model not in ("deficit", "weighted_deficit", "roll", "separated", "projection_only"):
        raise ValueError(f"Unknown wind wake model: {wake_model}")
    if stratified:
        nx, ny, nz = grid.cells
        if (boxes or solid.shape != (nz, ny, nx) or solid.any() or ambient.shape != (nz, 3)
                or not np.isfinite(ambient).all() or ambient[:, 2].any()):
            raise ValueError("A stratified wind requires an open domain and a horizontal layer profile")
        # With no horizontal gradients and no vertical speed the divergence
        # is zero. Keep only the vertical profiles and broadcast the faces.
        return FaceWind(np.broadcast_to(ambient[:, 0, None, None], (nz, ny, nx + 1)),
                        np.broadcast_to(ambient[:, 1, None, None], (nz, ny + 1, nx)),
                        np.broadcast_to(0., (nz + 1, ny, nx)))
    if wake_model == "projection_only":
        return project_wind(grid, solid, ambient, ambient, plan=plan)
    if wake_model == "roll":
        return project_wind(grid, solid, seed_recirculation(grid, ambient, direction, boxes), ambient, plan=plan)
    if wake_model == "separated":
        seeded, fraction = seed_separated_wake(grid, ambient, direction, boxes)
        return project_wind(grid, solid, seeded, ambient, correction_mobility=fraction**2, plan=plan)
    fraction = _wake_speed_fraction(grid, direction, boxes)
    # Penalize corrections relative to the retained speed scale in the wake.
    mobility = fraction**2 if wake_model == "weighted_deficit" and boxes else None
    return project_wind(grid, solid, ambient * fraction[..., None], ambient,
                        correction_mobility=mobility, plan=plan)


@dataclass(frozen=True)
class WindProjectionPlan:
    cells: tuple
    spacing_m: tuple
    solid: np.ndarray
    ids: np.ndarray
    edges: tuple
    matrix: sparse.csr_matrix
    components: np.ndarray
    preconditioner: sparse.csr_matrix
    diagonal_slots: np.ndarray
    edge_slots: tuple
    anchors: np.ndarray


def _fluid_ids(solid):
    ids = np.full(solid.shape, -1, dtype=int)
    count = np.count_nonzero(~solid)
    if not count:
        raise ValueError("No fluid cells")
    ids[~solid] = np.arange(count)
    return ids, count


def _pressure_system(edges, spacing, count):
    rows, columns, values = [], [], []
    for (left, right, _, mobility), width in zip(edges, spacing, strict=True):
        rows.extend((left, right, left, right))
        columns.extend((left, right, right, left))
        weight = np.broadcast_to(mobility / width**2, left.shape)
        values.extend((weight, weight, -weight, -weight))
    matrix = sparse.coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                               shape=(count, count)).tocsr()
    _, labels = connected_components(matrix, directed=False)
    anchors = np.unique(labels, return_index=True)[1]
    pin = np.zeros(count)
    pin[anchors] = 1
    matrix += sparse.diags(pin, format="csr")
    diagonal = sparse.diags(1 / matrix.diagonal(), format="csr")
    return matrix, labels, diagonal


def prepare_wind_projection(grid, solid):
    """Prepare the flow topology and the pressure matrix pattern for a fixed geometry."""
    solid = np.asarray(solid)
    if solid.shape != grid.cells[::-1] or solid.dtype != np.bool_:
        raise ValueError("Expected a Boolean solid mask matching the grid")
    solid = solid.copy()
    solid.flags.writeable = False
    ids, count = _fluid_ids(solid)
    edges = []
    for axis in (2, 1, 0):
        indices = np.moveaxis(ids, axis, 0)
        active = (indices[:-1] >= 0) & (indices[1:] >= 0)
        edges.append((indices[:-1][active], indices[1:][active], active, 1.))
    matrix, components, prec = _pressure_system(edges, grid.spacing_m, count)
    matrix.sort_indices()
    row = np.repeat(np.arange(count, dtype=np.int64), np.diff(matrix.indptr))
    positions = row * count + matrix.indices
    diagonal = np.searchsorted(positions, np.arange(count, dtype=np.int64) * (count + 1))
    edge_slots = tuple((np.searchsorted(positions, left.astype(np.int64) * count + right),
                        np.searchsorted(positions, right.astype(np.int64) * count + left))
                       for left, right, _, _ in edges)
    anchors = np.unique(components, return_index=True)[1]
    return WindProjectionPlan(tuple(grid.cells), tuple(grid.spacing_m), solid, ids, tuple(edges), matrix, components, prec,
                              diagonal, edge_slots, anchors)


def _refill_wind_projection(plan, edges):
    count = plan.matrix.shape[0]
    diagonal = np.zeros(count)
    data = np.empty_like(plan.matrix.data)
    for (left, right, _, mobility), (a, b), width in zip(edges, plan.edge_slots, plan.spacing_m, strict=True):
        weight = mobility / width**2
        data[a] = data[b] = -weight
        diagonal += np.bincount(left, weights=weight, minlength=count)
        diagonal += np.bincount(right, weights=weight, minlength=count)
    diagonal[plan.anchors] += 1.
    data[plan.diagonal_slots] = diagonal
    matrix = sparse.csr_matrix((data, plan.matrix.indices, plan.matrix.indptr), shape=plan.matrix.shape)
    return matrix, plan.components, sparse.diags(1. / diagonal, format="csr")


def project_wind(grid, solid, cell_velocity, boundary_velocity, *, correction_mobility=None, geometry=None, plan=None):
    """Remove cell divergence while preserving the specified outer flux.

    The pressure correction is a graph Laplacian across fluid-fluid faces.
    Solid faces and top/bottom have zero normal speed. Horizontal outer
    normal speeds are prescribed by the supplied boundary field.
    With cell mobilities, the face adjustment minimizes the squared velocity
    change divided by the harmonic mean mobility, subject to zero divergence.
    """
    shape = grid.cells[::-1]
    if solid.shape != shape or cell_velocity.shape != (*shape, 3) or boundary_velocity.shape != cell_velocity.shape:
        raise ValueError("Wind and mask must match the grid")
    if not np.isfinite(cell_velocity).all() or not np.isfinite(boundary_velocity).all():
        raise ValueError("Wind must be finite")
    if plan is not None and (geometry is not None or plan.cells != tuple(grid.cells) or plan.spacing_m != tuple(grid.spacing_m)
                             or not np.array_equal(plan.solid, solid)):
        raise ValueError("Projection plan needs unchanged staircase geometry and grid")
    if geometry is not None:
        if not np.array_equal(geometry.solid, solid):
            raise ValueError("Solid mask must match the cut-cell volumes")
        if geometry.split_cells.any():
            raise ValueError("Disconnected fluid pockets in a cut cell require a resolved connectivity layout")
    if correction_mobility is not None:
        correction_mobility = np.asarray(correction_mobility, dtype=float)
        if (correction_mobility.shape != shape or not np.isfinite(correction_mobility).all()
                or np.any(correction_mobility <= 0)):
            raise ValueError("Correction mobilities must be finite, positive, and match the grid")
    ids, count = _fluid_ids(solid) if plan is None else (plan.ids, plan.matrix.shape[0])
    faces, edges = [], []
    for component, axis in enumerate((2, 1, 0)):
        velocity = np.moveaxis(cell_velocity[..., component], axis, 0)
        boundary = np.moveaxis(boundary_velocity[..., component], axis, 0)
        indices = np.moveaxis(ids, axis, 0)
        active = ((indices[:-1] >= 0) & (indices[1:] >= 0) if plan is None else plan.edges[component][2])
        area = None
        if geometry is not None:
            area = np.moveaxis(geometry.open_xyz[component], axis, 0)
            active &= area[1:-1] > 0.
        face = np.zeros((velocity.shape[0] + 1, *velocity.shape[1:]))
        face[1:-1] = np.where(active, (velocity[:-1] + velocity[1:]) / 2, 0)
        if component != 2:
            face[0] = np.where(indices[0] >= 0, boundary[0], 0)
            face[-1] = np.where(indices[-1] >= 0, boundary[-1], 0)
        if area is not None:
            face *= area
        faces.append(np.moveaxis(face, 0, axis))
        mobility = 1.
        if correction_mobility is not None:
            cells = np.moveaxis(correction_mobility, axis, 0)
            low, high = cells[:-1][active], cells[1:][active]
            smaller, larger = np.minimum(low, high), np.maximum(low, high)
            mobility = smaller / (0.5 + 0.5 * smaller / larger)
        if area is not None:
            mobility = mobility * area[1:-1][active]
        if plan is None:
            edges.append((indices[:-1][active], indices[1:][active], active, mobility))
        elif correction_mobility is not None:
            left, right, _, _ = plan.edges[component]
            edges.append((left, right, active, mobility))
    initial = divergence(FaceWind(*faces), grid.spacing_m)[~solid]
    if np.max(np.abs(initial)) <= 1e-12:
        return FaceWind(*faces, geometry)
    if plan is None:
        matrix, labels, diagonal = _pressure_system(edges, grid.spacing_m, count)
    elif correction_mobility is not None:
        matrix, labels, diagonal = _refill_wind_projection(plan, edges)
    else:
        edges = plan.edges
        matrix, labels, diagonal = plan.matrix, plan.components, plan.preconditioner
    if np.max(np.abs(np.bincount(labels, weights=initial))) > 1e-8:
        raise ValueError("Prescribed boundary flux is unbalanced in a fluid region")
    potential, status = cg(matrix, -initial, M=diagonal, rtol=1e-9, atol=1e-11, maxiter=5000)
    if status != 0:
        raise RuntimeError(f"Wind projection did not converge (CG status {status})")
    for face, (left, right, active, mobility), width, axis in zip(faces, edges, grid.spacing_m, (2, 1, 0)):
        interior = np.moveaxis(face, axis, 0)[1:-1]
        interior[active] -= mobility * (potential[right] - potential[left]) / width
    return FaceWind(*faces, geometry)
