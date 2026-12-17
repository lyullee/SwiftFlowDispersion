"""Frame-integrated hydrogen and cold-enthalpy budgets for cut-network subregions."""

import numpy as np


CARRIER_COMPONENTS = ("background", "source_expansion", "thermal_expansion", "pressure")


class CutPlumeBudget:
    """Accumulate exactly the exchange applied to selected connected volumes."""

    def __init__(self, network, regions):
        self.network = network
        self.regions = np.asarray(regions, dtype=bool)
        if self.regions.ndim != 2 or self.regions.shape[1] != len(network.parent):
            raise ValueError("Regions must match the connected fluid volumes")
        left, right = network.link_ends.T
        self.faces = []
        self.vertical_faces = []
        self.exterior = []
        vertical = network.link_axes == 2
        for region in self.regions:
            orientation = region[right].astype(int) - region[left]
            hits = np.flatnonzero(orientation)
            self.faces.append((hits, orientation[hits]))
            vz = orientation[vertical]
            hits = np.flatnonzero(vz)
            self.vertical_faces.append((hits, vz[hits]))
            self.exterior.append(np.flatnonzero(region[network.boundary_nodes]))
        self.frames = []

    def begin(self, state):
        self.start = self.regions @ state[:, :2]
        # Each face contribution is stored in lower/upper x, y and z order.
        self.advection = np.zeros((len(self.regions), 3, 2, 2))
        self.diffusion = np.zeros_like(self.advection)
        self.carrier_terms = np.zeros((len(CARRIER_COMPONENTS), *self.advection.shape))
        self.drift = np.zeros((len(self.regions), 2))
        self.boundary = np.zeros_like(self.drift)
        self.heat = np.zeros_like(self.drift)
        self.source = np.zeros_like(self.drift)

    def carrier(self, state, flow, conductance, dt, components):
        net = self.network
        for i, (indices, sign) in enumerate(self.faces):
            lower, upper = net.link_ends[indices].T
            a = state[lower, :2] / net.volume_m3[lower, None]
            b = state[upper, :2] / net.volume_m3[upper, None]
            speed = flow.interior_m3_s[indices, None]
            direction = net.link_axes[indices]
            face_side = (sign < 0).astype(int)
            orientation = dt * sign[:, None]
            donor = orientation * np.where(speed >= 0., a, b)
            advective = speed * donor
            for j, (component, scale) in enumerate(components):
                if component is not None and scale:
                    contribution = (scale * component.interior_m3_s[indices, None]) * donor
                    np.add.at(self.carrier_terms[j, i], (direction, face_side), contribution)
            diffusive = orientation * conductance[indices, None] * (a - b)
            np.add.at(self.advection[i], (direction, face_side), advective)
            np.add.at(self.diffusion[i], (direction, face_side), diffusive)
            outside = self.exterior[i]
            cells = net.boundary_nodes[outside]
            removal = np.maximum(flow.boundary_out_m3_s[outside], 0.) / net.volume_m3[cells]
            self.boundary[i] -= dt * (removal @ state[cells, :2])

    def vertical(self, transfer):
        for i, (indices, sign) in enumerate(self.vertical_faces):
            self.drift[i] += sign @ transfer[indices, :2]

    def add_heat(self, occupied, energy):
        self.heat[:, 1] -= self.regions[:, occupied] @ energy

    def add_source(self, nodes, supplied):
        self.source += self.regions[:, nodes] @ supplied

    def finish(self, state):
        mass_change = self.regions @ state[:, :2] - self.start
        expected = ((self.advection + self.diffusion).sum(axis=(1, 2)) + self.drift
                    + self.boundary + self.heat + self.source)
        self.frames.append(dict(storage_start=self.start, storage_change=mass_change,
                                advection=self.advection, carrier_terms=self.carrier_terms,
                                diffusion=self.diffusion, drift=self.drift,
                                exterior=self.boundary, heat=self.heat, source=self.source,
                                residual=mass_change-expected))
