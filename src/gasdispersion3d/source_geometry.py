"""Conservative volume support for a distributed vapor source."""

import numpy as np


def box_source_weights(grid, solid, lower_xyz_m, upper_xyz_m):
    """Return (cell_xyz, mass_fraction) pairs for a wholly fluid volume."""
    lower = np.asarray(lower_xyz_m, dtype=float)
    upper = np.asarray(upper_xyz_m, dtype=float)
    spacing = np.asarray(grid.spacing_m)
    extent = spacing * grid.cells
    if (lower.shape != (3,) or upper.shape != (3,) or not np.isfinite([lower, upper]).all()
            or np.any(lower < 0) or np.any(upper > extent) or np.any(upper <= lower)
            or solid.shape != grid.cells[::-1] or solid.dtype != np.bool_):
        raise ValueError("Source support must be a positive box inside the grid")
    overlaps = []
    for count, width, lo, hi in zip(grid.cells, spacing, lower, upper, strict=True):
        edges = np.arange(count + 1) * width
        overlap = np.maximum(0., np.minimum(hi, edges[1:]) - np.maximum(lo, edges[:-1]))
        indices = np.flatnonzero(overlap)
        overlaps.append((indices, overlap[indices]))
    (ix, wx), (iy, wy), (iz, wz) = overlaps
    if np.any(solid[np.ix_(iz, iy, ix)]):
        raise ValueError("Source volume overlaps a solid cell")
    weights = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
    weights /= weights.sum()
    return [((int(ix[x]), int(iy[y]), int(iz[z])), float(weights[z, y, x]))
            for z, y, x in np.ndindex(weights.shape)]
