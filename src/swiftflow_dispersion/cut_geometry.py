"""Finite-volume geometry for vertical prisms clipped against a Cartesian grid."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CutCellGeometry:
    """Fluid volume fraction, open area fraction and disconnected cells."""

    fluid_fraction: np.ndarray
    open_xyz: tuple[np.ndarray, np.ndarray, np.ndarray]
    split_cells: np.ndarray
    slabs: tuple = ()

    @property
    def solid(self):
        return self.fluid_fraction == 0.


def _fractions(value):
    clipped = np.clip(value, 0., 1.)
    clipped[clipped < 1e-12] = 0.
    clipped[clipped > 1. - 1e-12] = 1.
    clipped.flags.writeable = False
    return clipped


def rasterize_prisms(grid, prisms=(), *, boxes=()):
    """Clip vertical polygonal solids and return open fractions in z, y, x order.

    Each prism has a footprint_xy_m ring, optional holes_xy_m, and z_bounds_m.
    Overlapping solids are unioned per vertical interval before intersection.
    A split cell is flagged when a horizontal section contains two or more
    disjoint fluid components. Such cells need explicit connectivity before
    they can be used in a coupled transport solve.
    """
    try:
        import shapely
        from shapely.geometry import Polygon
    except ImportError as error:
        raise ImportError("Prism geometry requires swiftflow-dispersion[geometry]") from error

    nx, ny, nz = grid.cells
    dx, dy, dz = grid.spacing_m
    obstacles = []
    for x0, y0, length, width, height in boxes:
        if not np.isfinite([x0, y0, length, width, height]).all() or min(length, width, height) <= 0.:
            raise ValueError("Invalid box bounds")
        obstacles.append((0., height, shapely.box(x0, y0, x0 + length, y0 + width)))
    for prism in prisms:
        z0, z1 = prism["z_bounds_m"]
        if not np.isfinite([z0, z1]).all() or not z0 < z1:
            raise ValueError("Prism height bounds must be finite and increasing")
        ring = np.asarray(prism["footprint_xy_m"], dtype=float)
        holes = tuple(np.asarray(hole, dtype=float) for hole in prism.get("holes_xy_m", ()))
        if any(points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all()
               for points in (ring, *holes)):
            raise ValueError("Prism rings must contain finite XY positions")
        polygon = Polygon(ring, holes)
        if not polygon.is_valid or polygon.area <= 0.:
            raise ValueError("Invalid prism footprint")
        obstacles.append((z0, z1, polygon))

    x_edges, y_edges, z_edges = (np.arange(n + 1) * d for n, d in zip(grid.cells, grid.spacing_m))
    cell_polygons = shapely.box(x_edges[None, :-1], y_edges[:-1, None], x_edges[None, 1:], y_edges[1:, None])
    xx, yy = np.meshgrid(x_edges, y_edges[:-1])
    u_side = shapely.linestrings(np.stack((np.stack((xx, yy), axis=-1),
                                          np.stack((xx, yy + dy), axis=-1)), axis=-2))
    xx, yy = np.meshgrid(x_edges[:-1], y_edges)
    v_side = shapely.linestrings(np.stack((np.stack((xx, yy), axis=-1),
                                          np.stack((xx + dx, yy), axis=-1)), axis=-2))
    sections, slabs = {}, []

    def clip_section(key):
        if key not in sections:
            union = shapely.union_all([obstacles[i][2] for i in key])
            areas = np.ones((ny, nx))
            u_open, v_open = np.ones((ny, nx + 1)), np.ones((ny + 1, nx))
            split = np.zeros((ny, nx), dtype=bool)
            if key:
                hit = shapely.intersects(cell_polygons, union)
                fluid = shapely.difference(cell_polygons[hit], union)
                areas[hit] = shapely.area(fluid) / (dx * dy)
                split[hit] = shapely.get_num_geometries(fluid) > 1
                for lines, out, width in ((u_side, u_open, dy), (v_side, v_open, dx)):
                    hit = shapely.intersects(lines, union)
                    out[hit] = 1. - shapely.length(shapely.intersection(lines[hit], union)) / width
            sections[key] = areas, u_open, v_open, split, union
        return sections[key]

    interior_levels = [level for low, high, _ in obstacles for level in (low, high)
                       if 0. < level < z_edges[-1]]
    levels = np.unique(np.r_[z_edges, interior_levels])
    fluid = np.zeros((nz, ny, nx))
    u_open, v_open, w_open = np.zeros((nz, ny, nx + 1)), np.zeros((nz, ny + 1, nx)), np.ones((nz + 1, ny, nx))
    split_cells = np.zeros_like(fluid, dtype=bool)
    for start, end in zip(levels[:-1], levels[1:]):
        middle = start + .5 * (end - start)
        layer = np.searchsorted(z_edges, middle, side="right") - 1
        key = tuple(i for i, (low, high, _) in enumerate(obstacles) if low < middle < high)
        area, u, v, split, union = clip_section(key)
        slabs.append((layer, start, end, union))
        portion = (end - start) / dz
        fluid[layer] += area * portion
        u_open[layer] += u * portion
        v_open[layer] += v * portion
        split_cells[layer] |= split
    for i, height in enumerate(z_edges):
        key = tuple(k for k, (low, high, _) in enumerate(obstacles) if low <= height <= high)
        w_open[i] = clip_section(key)[0]
    # Distinct solid slabs inside a model cell can separate its fluid even
    # when each individual horizontal section is connected.
    previous_layer = -1
    wetted_sections = {id(section[-1]): section[0] > 1e-12 for section in sections.values()}
    for layer, _, _, union in slabs:
        if layer != previous_layer:
            previous_layer = layer
            had_fluid = np.zeros((ny, nx), dtype=bool)
            was_dry = np.zeros((ny, nx), dtype=bool)
        wet = wetted_sections[id(union)]
        split_cells[layer] |= wet & was_dry
        was_dry |= had_fluid & ~wet
        had_fluid |= wet
    for i in range(1, len(slabs)):
        layer, _, _, lower_solid = slabs[i - 1]
        upper_layer, _, _, upper_solid = slabs[i]
        if layer != upper_layer or lower_solid is upper_solid or lower_solid.is_empty or upper_solid.is_empty:
            continue
        joined_solid = shapely.union(lower_solid, upper_solid)
        hit = shapely.intersects(cell_polygons, joined_solid)
        common = shapely.area(shapely.difference(cell_polygons[hit], joined_solid))
        low = shapely.area(shapely.difference(cell_polygons[hit], lower_solid))
        high = shapely.area(shapely.difference(cell_polygons[hit], upper_solid))
        split_cells[layer, hit] |= (common < dx * dy * 1e-12) & (low > 0.) & (high > 0.)
    return CutCellGeometry(_fractions(fluid), tuple(_fractions(a) for a in (u_open, v_open, w_open)),
                           split_cells, tuple(slabs))


def binary_cut_geometry(grid, solid):
    """Represent a Boolean Cartesian mask with exact open faces."""
    if solid.shape != grid.cells[::-1] or solid.dtype != np.bool_:
        raise ValueError("Solid mask must be boolean and match the grid")
    openings = []
    for axis in (2, 1, 0):
        fluid = np.moveaxis(~solid, axis, 0)
        face = np.empty((fluid.shape[0] + 1, *fluid.shape[1:]))
        face[0] = fluid[0]
        face[-1] = fluid[-1]
        face[1:-1] = fluid[:-1] & fluid[1:]
        openings.append(np.moveaxis(face, 0, axis))
    return CutCellGeometry((~solid).astype(float), tuple(openings), np.zeros_like(solid))


def staircase_geometry(grid, geometry):
    """Use cell-center occupancy for a geometry-only comparison."""
    from shapely import intersects_xy

    x, y, z = grid.centers_xyz_m
    solid = np.zeros(grid.cells[::-1], dtype=bool)
    for layer, lo, hi, obstacles in geometry.slabs:
        if lo <= z[layer] <= hi:
            solid[layer] |= intersects_xy(obstacles, x[None, :], y[:, None])
    binary = binary_cut_geometry(grid, solid)
    return CutCellGeometry(binary.fluid_fraction, binary.open_xyz, binary.split_cells, geometry.slabs)
