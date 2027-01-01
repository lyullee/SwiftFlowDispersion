"""Instantaneous volume and exterior-boundary checks on two-level cut meshes."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RefinedCloudSnapshot:
    time_s: float
    thresholds_volpct: tuple[float, ...]
    volumes_m3: tuple[float, ...]
    horizontal_distances_m: tuple[float, ...]
    contacted_boundaries: tuple[tuple[str, ...], ...]
    peaks_volpct: tuple[float, ...]


class RefinedCloudMonitor:
    """Collect instantaneous threshold metrics through the plume frame callback.

    Extent uses leaf centers. Boundary contact is a threshold hit on a leaf
    adjoining an open exterior face. The impermeable ground is excluded.
    """

    def __init__(self, network, diagnose, source_xyz_m, thresholds_volpct=(.5, 4.), *, sample_leaf_ids=()):
        source = np.asarray(source_xyz_m, dtype=float)
        thresholds = np.asarray(tuple(thresholds_volpct), dtype=float)
        if source.shape != (3,) or not np.isfinite(source).all():
            raise ValueError("Source must contain three finite coordinates in meters")
        if not thresholds.size or thresholds.ndim != 1 or not np.isfinite(thresholds).all() or np.any(
            (thresholds <= 0.) | (thresholds > 100.)
        ):
            raise ValueError("Thresholds must be in (0, 100] vol%")
        self.network = network
        self.diagnose = diagnose
        self.thresholds_volpct = tuple(float(value) for value in thresholds)
        self.sample_leaf_ids = tuple(np.asarray(ids, dtype=int) for ids in sample_leaf_ids)
        self.snapshots: list[RefinedCloudSnapshot] = []
        self.radius = np.linalg.norm(network.leaf_centers_m[:, :2] - source[:2], axis=1)
        side_names = (("west", "east"), ("south", "north"), ("ground", "top"))
        self.boundary_leaves = {}
        for axis, labels in enumerate(side_names):
            for side, name in zip((-1, 1), labels, strict=True):
                if name == "ground":
                    continue
                open_faces = ((network.boundary_axes == axis) & (network.boundary_side == side)
                              & (network.boundary_area_m2 > 0.))
                self.boundary_leaves[name] = np.unique(network.parent[network.boundary_nodes[open_faces]])

    def __call__(self, time_s, state):
        """Observe extensive node state (H2 kg, cold enthalpy J, momentum)."""
        net = self.network
        densities = state[:, :2] / net.volume_m3[:, None]
        mass, cold = (net.cell_means(densities[:, channel]) for channel in range(2))
        concentration = np.asarray(self.diagnose(mass, cold)[0])
        if concentration.shape != net.leaf_volume_m3.shape or not np.isfinite(concentration).all():
            raise ValueError("Diagnosis must return finite vol% at every leaf")
        volumes, distances, boundaries = [], [], []
        for level in self.thresholds_volpct:
            hit = concentration >= level
            volumes.append(float(net.leaf_volume_m3[hit].sum()))
            distances.append(float(self.radius[hit].max(initial=0.)))
            boundaries.append(tuple(name for name, cells in self.boundary_leaves.items() if hit[cells].any()))
        peaks = (float(concentration.max(initial=0.)), *(
            float(concentration[ids].max(initial=0.)) for ids in self.sample_leaf_ids
        ))
        self.snapshots.append(RefinedCloudSnapshot(float(time_s), self.thresholds_volpct, tuple(volumes),
                                                    tuple(distances), tuple(boundaries), peaks))
