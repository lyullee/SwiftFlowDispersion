"""Conservative fixed two-level refinement of a cut-cell network."""

from dataclasses import dataclass

import numpy as np

from .cut_plume import _ground_contact_area
from .cut_transport import build_cut_network
from .source_geometry import VaporSourceBox


@dataclass(frozen=True)
class RefinedCutNetwork:
    """Fluid volumes on non-overlapping coarse and fine leaves."""

    coarse: object
    fine: object
    lower_m: np.ndarray
    upper_m: np.ndarray
    coarse_to_node: np.ndarray
    fine_offset: int
    parent: np.ndarray
    volume_m3: np.ndarray
    link_ends: np.ndarray
    link_axes: np.ndarray
    link_area_m2: np.ndarray
    link_distance_m: np.ndarray
    link_left_weight: np.ndarray
    boundary_nodes: np.ndarray
    boundary_axes: np.ndarray
    boundary_side: np.ndarray
    boundary_area_m2: np.ndarray
    floor_area_m2: np.ndarray
    leaf_centers_m: np.ndarray
    leaf_spacing_m: np.ndarray
    leaf_volume_m3: np.ndarray
    interface_start: int

    @property
    def field_shape(self):
        return self.leaf_volume_m3.shape

    def node_diffusivity(self, coefficients):
        return np.broadcast_to(coefficients, self.field_shape)[self.parent]

    def cell_means(self, concentration):
        mass = np.bincount(self.parent, weights=concentration * self.volume_m3,
                           minlength=len(self.leaf_volume_m3))
        return mass / self.leaf_volume_m3

    def node_at(self, xyz):
        xyz = np.asarray(xyz, dtype=float)
        if np.all((self.lower_m <= xyz) & (xyz < self.upper_m)):
            return self.fine_offset + self.fine.node_at(xyz - self.lower_m)
        node = self.coarse_to_node[self.coarse.node_at(xyz)]
        if node < 0:
            raise ValueError("Point must select a leaf in the refined network")
        return node

    def box_source_weights(self, source):
        a = np.asarray(source.lower_xyz_m)
        b = np.asarray(source.upper_xyz_m)
        if np.all(a >= self.lower_m) and np.all(b <= self.upper_m):
            local = VaporSourceBox(tuple(a - self.lower_m), tuple(b - self.lower_m))
            return [(self.fine_offset + node, weight) for node, weight in self.fine.box_source_weights(local)]
        if np.any((b <= self.lower_m) | (a >= self.upper_m)):
            return [(self.coarse_to_node[node], weight) for node, weight in self.coarse.box_source_weights(source)]
        raise ValueError("A vapor source box must lie entirely on one level")


def build_refined_cut_network(coarse_grid, coarse_geometry, fine_grid, fine_geometry, lower_xyz):
    """Replace a coarse block with 2:1 fine cells and connect shared subfaces.

    Interfaces must pass through whole fluid cells. Obstacles and split cells
    within each block keep the original cut-cell connectivity. A block can
    touch the floor, where the original impermeable condition is preserved.
    """
    original = np.asarray(lower_xyz)
    if original.shape != (3,) or not np.issubdtype(original.dtype, np.integer):
        raise ValueError("Refinement bounds must use coarse XYZ indices")
    lower = original.astype(int)
    shape = np.asarray(coarse_grid.cells)
    fine_shape = np.asarray(fine_grid.cells)
    widths = np.asarray(coarse_grid.spacing_m)
    if np.any(fine_shape % 2) or not np.array_equal(widths, 2 * np.asarray(fine_grid.spacing_m)):
        raise ValueError("The fine block must have exactly 2:1 spacing and even cell counts")
    upper = lower + fine_shape // 2
    if (np.any(lower < 0) or np.any(lower[:2] == 0) or np.any(upper >= shape)):
        raise ValueError("Keep refined interfaces inside the domain, except at the floor")
    coarse = build_cut_network(coarse_grid, coarse_geometry)
    fine = build_cut_network(fine_grid, fine_geometry)
    coarse_xyz = np.stack(np.unravel_index(coarse.parent, tuple(shape[::-1]))[::-1], axis=-1)
    keep = ~np.all((coarse_xyz >= lower) & (coarse_xyz < upper), axis=1)
    coarse_to_node = np.full(len(keep), -1, dtype=int)
    offset = np.count_nonzero(keep)
    coarse_to_node[keep] = np.arange(offset)
    keep_edges = keep[coarse.link_ends].all(axis=1)
    coarse_edges = coarse_to_node[coarse.link_ends[keep_edges]]

    ends, axes, areas, distances, weights = [], [], [], [], []
    for axis in range(3):
        tangent = np.delete(np.arange(3), axis)
        face_size = np.prod(widths[tangent]) * .25
        for side in (0, 1):
            if axis == 2 and side == 0 and lower[2] == 0:
                continue
            fine_axis = fine_shape[axis] - 1 if side else 0
            coarse_axis = upper[axis] if side else lower[axis] - 1
            for ab in np.ndindex(*fine_shape[tangent]):
                f = np.empty(3, dtype=int)
                f[axis], f[tangent] = fine_axis, ab
                c = lower + f // 2
                c[axis] = coarse_axis
                f_index, c_index = tuple(f[::-1]), tuple(c[::-1])
                if fine_geometry.fluid_fraction[f_index] != 1. or coarse_geometry.fluid_fraction[c_index] != 1.:
                    raise ValueError("A refinement interface intersects an obstacle cell")
                ff, cc = f.copy(), c.copy()
                ff[axis] += side
                cc[axis] += 1 - side
                if (fine_geometry.open_xyz[axis][tuple(ff[::-1])] != 1.
                        or coarse_geometry.open_xyz[axis][tuple(cc[::-1])] != 1.):
                    raise ValueError("A refinement interface intersects a closed face")
                nodes_f, nodes_c = fine.by_cell[f_index], coarse.by_cell[c_index]
                if len(nodes_f) != 1 or len(nodes_c) != 1:
                    raise ValueError("A refinement interface must have one volume per adjacent cell")
                n_f = offset + nodes_f[0][0]
                n_c = coarse_to_node[nodes_c[0][0]]
                ends.append((n_f, n_c) if side else (n_c, n_f))
                axes.append(axis)
                areas.append(face_size)
                distances.append(.75 * widths[axis])
                weights.append(2. / 3. if side else 1. / 3.)

    coarse_local, coarse_parent = np.unique(coarse.parent[keep], return_inverse=True)
    fine_local, fine_parent = np.unique(fine.parent, return_inverse=True)
    fine_xyz = np.stack(np.unravel_index(fine_local, tuple(fine_shape[::-1]))[::-1], axis=-1)
    c_xyz = np.stack(np.unravel_index(coarse_local, tuple(shape[::-1]))[::-1], axis=-1)
    centers = np.r_[(c_xyz + .5) * widths, lower * widths + (fine_xyz + .5) * widths / 2]
    leaf_spacing = np.r_[np.broadcast_to(widths, (len(c_xyz), 3)),
                         np.broadcast_to(widths / 2, (len(fine_xyz), 3))]
    parent = np.r_[coarse_parent, len(coarse_local) + fine_parent]
    volume = np.r_[coarse.volume_m3[keep], fine.volume_m3]
    floor_fine = (_ground_contact_area(fine, fine_geometry) if lower[2] == 0 else np.zeros(len(fine.parent)))
    return RefinedCutNetwork(
        coarse, fine, lower * widths, upper * widths, coarse_to_node, offset, parent, volume,
        np.concatenate((coarse_edges, fine.link_ends + offset, np.asarray(ends, dtype=int))),
        np.r_[coarse.link_axes[keep_edges], fine.link_axes, np.asarray(axes, dtype=int)],
        np.r_[coarse.link_area_m2[keep_edges], fine.link_area_m2, areas],
        np.r_[coarse.link_distance_m[keep_edges], fine.link_distance_m, distances],
        np.r_[np.full(len(coarse_edges) + len(fine.link_ends), .5), weights],
        coarse_to_node[coarse.boundary_nodes], coarse.boundary_axes, coarse.boundary_side, coarse.boundary_area_m2,
        np.r_[_ground_contact_area(coarse, coarse_geometry)[keep], floor_fine],
        centers, leaf_spacing, np.bincount(parent, weights=volume),
        len(coarse_edges) + len(fine.link_ends),
    )
