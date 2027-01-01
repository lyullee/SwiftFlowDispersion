from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VaporSourceBox:
    """Bounds of a fixed physical vapor release volume, in grid coordinates."""
    lower_xyz_m: tuple[float, float, float]
    upper_xyz_m: tuple[float, float, float]


def _box_overlaps(grid, lower_xyz_m, upper_xyz_m):
    lower = np.asarray(lower_xyz_m, dtype=float)
    upper = np.asarray(upper_xyz_m, dtype=float)
    spacing = np.asarray(grid.spacing_m)
    if (lower.shape != (3,) or upper.shape != (3,) or not np.isfinite([lower, upper]).all()
            or np.any(lower < 0) or np.any(upper > spacing * grid.cells) or np.any(upper <= lower)):
        raise ValueError("Source support must be a positive box inside the grid")
    overlaps = []
    for count, width, lo, hi in zip(grid.cells, spacing, lower, upper, strict=True):
        edges = np.arange(count + 1) * width
        low = np.maximum(lo, edges[:-1])
        high = np.minimum(hi, edges[1:])
        indices = np.flatnonzero(high > low)
        overlaps.append((indices, low[indices], high[indices]))
    return overlaps


def box_source_weights(grid, solid, lower_xyz_m, upper_xyz_m):
    """Return (cell_xyz, mass_fraction) pairs for a wholly fluid volume."""
    if solid.shape != grid.cells[::-1] or solid.dtype != np.bool_:
        raise ValueError("Source solid mask must be boolean and match the grid")
    (ix, x0, x1), (iy, y0, y1), (iz, z0, z1) = _box_overlaps(grid, lower_xyz_m, upper_xyz_m)
    if np.any(solid[np.ix_(iz, iy, ix)]):
        raise ValueError("Source volume overlaps a solid cell")
    weights = (z1 - z0)[:, None, None] * (y1 - y0)[None, :, None] * (x1 - x0)[None, None, :]
    weights /= weights.sum()
    return [((int(ix[x]), int(iy[y]), int(iz[z])), float(weights[z, y, x]))
            for z, y, x in np.ndindex(weights.shape)]


def cut_box_source_weights(network, source):
    """Return (node, mass_fraction) pairs, respecting split fluid components."""
    from shapely import box

    (ix, x0, x1), (iy, y0, y1), (iz, z0, z1) = _box_overlaps(
        network.grid, source.lower_xyz_m, source.upper_xyz_m,
    )
    weighted_nodes = []
    for k, j, i in np.ndindex(len(iz), len(iy), len(ix)):
        footprint = box(x0[i], y0[j], x1[i], y1[j])
        depth = z1[k] - z0[k]
        cell = (iz[k], iy[j], ix[i])
        weights = []
        for node, pieces in network.by_cell.get(cell, ()):
            if pieces is None:
                slabs = network.slabs.get(cell[0], ())
                fluid = sum(
                    max(0., min(z1[k], hi) - max(z0[k], lo)) * footprint.difference(solid).area
                    for lo, hi, solid in slabs
                ) if slabs else footprint.area * depth
            else:
                fluid = sum(
                    max(0., min(z1[k], hi) - max(z0[k], lo)) * footprint.intersection(piece).area
                    for lo, hi, piece in pieces
                )
            if fluid > 0.:
                weights.append((node, fluid))
        if not np.isclose(sum(w for _, w in weights), footprint.area * depth, rtol=1e-10, atol=0.):
            raise ValueError("Source volume overlaps a solid cut volume")
        weighted_nodes.extend(weights)
    volume = sum(w for _, w in weighted_nodes)
    return [(node, w / volume) for node, w in weighted_nodes]
