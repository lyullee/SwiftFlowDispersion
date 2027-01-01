"""Pressure projection and conservative transport on separated cut-cell volumes."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg, gmres, spilu, spsolve


@dataclass(frozen=True)
class CutNetwork:
    grid: object
    parent: np.ndarray
    volume_m3: np.ndarray
    link_ends: np.ndarray
    link_axes: np.ndarray
    link_area_m2: np.ndarray
    boundary_nodes: np.ndarray
    boundary_axes: np.ndarray
    boundary_side: np.ndarray
    boundary_area_m2: np.ndarray
    by_cell: dict
    slabs: dict

    @property
    def field_shape(self):
        return self.grid.cells[::-1]

    @property
    def link_distance_m(self):
        return np.asarray(self.grid.spacing_m)[self.link_axes]

    @property
    def link_left_weight(self):
        return .5

    def node_diffusivity(self, coefficients):
        return np.broadcast_to(coefficients, self.field_shape).reshape(-1)[self.parent]

    def box_source_weights(self, source):
        from .source_geometry import cut_box_source_weights

        return cut_box_source_weights(self, source)

    def node_at(self, xyz):
        """Locate a point in its actual fluid component, including split cells."""
        from shapely import Point

        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("Expected a finite point in the cut network")
        ijk = np.floor(xyz / self.grid.spacing_m).astype(int)
        if np.any(ijk < 0) or np.any(ijk >= self.grid.cells):
            raise ValueError("Point is outside the cut grid")
        cell = tuple(ijk[::-1])
        point = Point(xyz[:2])
        if any(lo <= xyz[2] <= hi and solid.covers(point) for lo, hi, solid in self.slabs.get(cell[0], ())):
            raise ValueError("Point lies in a solid obstruction")
        for node, pieces in self.by_cell.get(cell, ()):
            if pieces is None or any(lo <= xyz[2] <= hi and part.covers(point) for lo, hi, part in pieces):
                return node
        raise ValueError("Point has no connected fluid volume")

    def cell_means(self, concentration):
        """Aggregate fluid-volume-weighted node values on the Cartesian grid."""
        size = int(np.prod(self.grid.cells))
        numerator = np.bincount(self.parent, weights=np.asarray(concentration) * self.volume_m3, minlength=size)
        denominator = np.bincount(self.parent, weights=self.volume_m3, minlength=size)
        return np.divide(numerator, denominator, out=np.full(size, np.nan),
                         where=denominator > 0.).reshape(self.grid.cells[::-1])


def build_cut_network(grid, geometry):
    """Split disconnected fluid pieces and connect them by actual shared faces."""
    from shapely import LineString, box

    dz, dy, dx = grid.spacing_m[::-1]
    widths = np.array([dx, dy, dz])
    volume = dx * dy * dz
    shape = grid.cells[::-1]
    slabs = defaultdict(list)
    for layer, lo, hi, solid in geometry.slabs:
        slabs[layer].append((lo, hi, solid))
    raw_pieces = {}

    def fluid_pieces(cell):
        if cell not in raw_pieces:
            k, j, i = cell
            footprint = box(i * dx, j * dy, (i + 1) * dx, (j + 1) * dy)
            parts = []
            for lo, hi, obstacle in slabs[k]:
                fluid = footprint.difference(obstacle)
                parts.extend((lo, hi, p) for p in getattr(fluid, "geoms", (fluid,)) if p.area > dx * dy * 1e-12)
            raw_pieces[cell] = tuple(parts)
        return raw_pieces[cell]

    def split_components(cell):
        pieces = fluid_pieces(cell)
        links = [(i, j) for i, (lo, hi, polygon) in enumerate(pieces)
                 for j, (other_lo, other_hi, other) in enumerate(pieces[:i])
                 if (lo == other_hi or hi == other_lo) and polygon.intersection(other).area > dx * dy * 1e-12]
        ij = np.asarray(links, dtype=int).reshape(-1, 2)
        graph = sparse.coo_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])), shape=(len(pieces), len(pieces)))
        count, labels = connected_components(graph, directed=False)
        return [tuple(p for p, label in zip(pieces, labels, strict=True) if label == i) for i in range(count)]

    by_cell, volume_m3, parent = {}, [], []
    for index in np.argwhere(~geometry.solid):
        cell = tuple(index)
        parts = split_components(cell) if geometry.split_cells[cell] else [None]
        by_cell[cell] = []
        for group in parts:
            parent.append(np.ravel_multi_index(cell, shape))
            by_cell[cell].append((len(volume_m3), group))
            volume_m3.append(geometry.fluid_fraction[cell] * volume if group is None else
                             sum((hi - lo) * poly.area for lo, hi, poly in group))

    def pieces_on(cell, slices):
        return slices if slices is not None else fluid_pieces(cell)

    def common_area(first, second, component):
        if component == 2:
            return sum(p.intersection(q).area for _, hi, p in first for lo, _, q in second if hi == lo)
        return sum(max(0., min(hi, end) - max(lo, start)) * p.intersection(q).length
                   for lo, hi, p in first for start, end, q in second if min(hi, end) > max(lo, start))

    link_ends, link_axes, link_area = [], [], []
    boundary_nodes, boundary_axes, boundary_side, boundary_area = [], [], [], []
    for component, open_fraction in enumerate(geometry.open_xyz):
        axis = 2 - component
        face_area = volume / widths[component]
        for face in np.argwhere(open_fraction > 0.):
            right = tuple(face)
            face[axis] -= 1
            left = tuple(face)
            face[axis] += 1
            left_nodes, right_nodes = by_cell.get(left, ()), by_cell.get(right, ())
            aperture = open_fraction[right] * face_area
            if left_nodes and right_nodes:
                for (first, a), (second, b) in product(left_nodes, right_nodes):
                    area = aperture if a is None and b is None else common_area(pieces_on(left, a),
                                                                                pieces_on(right, b), component)
                    if area > face_area * 1e-12:
                        link_ends.append((first, second))
                        link_axes.append(component)
                        link_area.append(area)
                continue
            if component == 2 or face[axis] not in (0, shape[axis]):
                continue
            cell, side, nodes = (left, 1., left_nodes) if left_nodes else (right, -1., right_nodes)
            for node, group in nodes:
                area = aperture
                if group is not None:
                    _, y, x = cell
                    line = (LineString([(face[2] * dx, y * dy), (face[2] * dx, (y + 1) * dy)])
                            if component == 0 else
                            LineString([(x * dx, face[1] * dy), ((x + 1) * dx, face[1] * dy)]))
                    area = sum((hi - lo) * poly.intersection(line).length for lo, hi, poly in group)
                if area > face_area * 1e-12:
                    boundary_nodes.append(node)
                    boundary_axes.append(component)
                    boundary_side.append(side)
                    boundary_area.append(area)
    return CutNetwork(grid, np.asarray(parent, dtype=int), np.asarray(volume_m3),
                      np.asarray(link_ends, dtype=int).reshape(-1, 2), np.asarray(link_axes, dtype=int),
                      np.asarray(link_area), np.asarray(boundary_nodes, dtype=int), np.asarray(boundary_axes, dtype=int),
                      np.asarray(boundary_side), np.asarray(boundary_area), by_cell, dict(slabs))


@dataclass(frozen=True)
class CutFlow:
    network: CutNetwork
    interior_m3_s: np.ndarray
    boundary_out_m3_s: np.ndarray

    def imbalance(self):
        net = self.network
        left, right = net.link_ends.T
        total = len(net.parent)
        return (np.bincount(left, weights=self.interior_m3_s, minlength=total)
                - np.bincount(right, weights=self.interior_m3_s, minlength=total)
                + np.bincount(net.boundary_nodes, weights=self.boundary_out_m3_s, minlength=total))

    def node_velocity_m_s(self):
        """Average normal speeds over the open faces of each fluid component."""
        net = self.network
        count = len(net.parent)
        nodes = np.r_[net.link_ends[:, 0], net.link_ends[:, 1], net.boundary_nodes]
        axes = np.r_[net.link_axes, net.link_axes, net.boundary_axes]
        index = nodes * 3 + axes
        area = np.r_[net.link_area_m2, net.link_area_m2, net.boundary_area_m2]
        flux = np.r_[self.interior_m3_s, self.interior_m3_s, self.boundary_out_m3_s * net.boundary_side]
        areas = np.bincount(index, weights=area, minlength=3 * count)
        rates = np.bincount(index, weights=flux, minlength=3 * count)
        return np.divide(rates, areas, out=np.zeros_like(rates), where=areas > 0.).reshape(-1, 3)


@dataclass(frozen=True)
class CutTracerResult:
    time_bounds_s: np.ndarray
    receptor_kg_m3: np.ndarray
    concentration_kg_m3: np.ndarray | None
    emitted_kg: float
    retained_kg: float
    exited_kg: float

    @property
    def balance_error_kg(self):
        return self.emitted_kg - self.retained_kg - self.exited_kg


@dataclass(frozen=True)
class CutProjectionPlan:
    network: CutNetwork
    conductance: np.ndarray
    components: np.ndarray
    matrix: sparse.csr_matrix
    preconditioner: sparse.csr_matrix


def prepare_cut_projection(network):
    """Prepare the geometry-only pressure operator and its preconditioner."""
    net = network
    left, right = net.link_ends.T
    if not len(net.parent):
        raise ValueError("No fluid cells")
    weight = net.link_area_m2 / net.link_distance_m
    count = len(net.parent)
    indices = np.r_[left, right], np.r_[right, left]
    edges = sparse.coo_matrix((np.tile(weight, 2), indices), shape=(count, count)).tocsr()
    _, labels = connected_components(edges, directed=False)
    anchors = np.unique(labels, return_index=True)[1]
    diagonal = np.asarray(edges.sum(axis=1)).ravel()
    diagonal[anchors] += 1.
    matrix = sparse.diags(diagonal, format="csr") - edges
    return CutProjectionPlan(net, weight, labels, matrix, sparse.diags(1. / diagonal, format="csr"))


def project_cut_flow(network, seed_m_s, boundary_m_s, *, plan=None):
    """Project total volume flux independently in each connected fluid region."""
    net = network
    if plan is not None and plan.network is not net:
        raise ValueError("The projection plan belongs to a different cut network")
    cells = net.grid.cells[::-1]
    seed, boundary = np.asarray(seed_m_s), np.asarray(boundary_m_s)
    if any(field.shape != (*cells, 3) or not np.isfinite(field).all() for field in (seed, boundary)):
        raise ValueError("Wind must match the finite Cartesian velocity field")
    if not len(net.parent):
        raise ValueError("No fluid cells")
    seed = seed.reshape(-1, 3)[net.parent]
    boundary = boundary.reshape(-1, 3)[net.parent[net.boundary_nodes], net.boundary_axes]
    return project_cut_node_flow(net, seed, boundary, plan=plan)


def project_cut_node_flow(network, seed_m_s, boundary_normal_m_s, *, plan=None):
    """Project node-centred velocity seeds and axis-aligned boundary components."""
    net = network
    if plan is not None and plan.network is not net:
        raise ValueError("The projection plan belongs to a different cut network")
    seed = np.asarray(seed_m_s)
    boundary = np.asarray(boundary_normal_m_s)
    if seed.shape != (len(net.parent), 3) or boundary.shape != net.boundary_nodes.shape:
        raise ValueError("Velocity seeds must match the cut network")
    if not len(net.parent) or not np.isfinite(seed).all() or not np.isfinite(boundary).all():
        raise ValueError("Projection requires nonempty finite node velocity seeds")
    left, right = net.link_ends.T
    axes = net.link_axes
    weight = net.link_left_weight
    a, b = seed[left, axes], seed[right, axes]
    face_velocity = weight * a + (1. - weight) * b if np.ndim(weight) else .5 * (a + b)
    initial = face_velocity * net.link_area_m2
    normal = boundary * net.boundary_side * net.boundary_area_m2
    rhs = -CutFlow(net, initial, normal).imbalance()
    if np.max(abs(rhs)) <= 1e-13:
        return CutFlow(net, initial, normal)
    projection = prepare_cut_projection(net) if plan is None else plan
    if np.max(abs(np.bincount(projection.components, weights=rhs))) > 1e-9:
        raise ValueError("Prescribed boundary flux is unbalanced in a separated fluid volume")
    potential, status = cg(projection.matrix, rhs, M=projection.preconditioner, rtol=1e-9,
                           atol=1e-12, maxiter=5000)
    if status:
        raise RuntimeError(f"Cut-network pressure projection failed to converge, status {status}")
    return CutFlow(net, initial - projection.conductance * (potential[right] - potential[left]), normal)


def _regular_outlet_potential(network, outlet_axis, outlet_side):
    """Diagonalize the open rectangular finite-volume Laplacian, when applicable."""
    shape = network.grid.cells[::-1]
    widths = np.asarray(network.grid.spacing_m)
    cell_volume = np.prod(widths)
    count = np.prod(shape)
    if not (len(network.parent) == count and np.array_equal(network.parent, np.arange(count))
            and np.allclose(network.volume_m3, cell_volume, rtol=1e-12, atol=0.)
            and np.allclose(network.link_area_m2, cell_volume / widths[network.link_axes], rtol=1e-12, atol=0.)
            and np.allclose(network.boundary_area_m2, cell_volume / widths[network.boundary_axes], rtol=1e-12, atol=0.)):
        return None
    return _rectangular_outlet_potential(network.grid, outlet_axis, outlet_side)


def _rectangular_outlet_potential(grid, outlet_axis, outlet_side):
    """Inverse for the full Cartesian grid, without any cut geometry."""
    from scipy.fft import dct, idct

    shape = grid.cells[::-1]
    widths = np.asarray(grid.spacing_m)
    cell_volume = np.prod(widths)
    # Zero normal gradient on the low face. A fixed zero value on the high
    # face uses a half-cell distance, and hence a quarter-wave cosine basis.
    mixed_axis = 2 - outlet_axis
    axes = tuple(axis for axis in range(3) if shape[axis] > 1)
    kinds = tuple(4 if axis == mixed_axis else 2 for axis in range(3))
    eigenvalues = np.zeros(shape)
    for axis, (length, dx) in enumerate(zip(shape, widths[::-1], strict=True)):
        modes = np.arange(length) + (.5 if axis == mixed_axis else 0.)
        scale = 4. * cell_volume / dx**2
        eigenvalues += (scale * np.sin(np.pi * modes / (2. * length))**2).reshape(
            tuple(length if i == axis else 1 for i in range(3)))

    def solve(rate):
        transformed = rate.reshape(shape)
        if outlet_side < 0:
            transformed = np.flip(transformed, axis=mixed_axis)
        for axis in axes:
            transformed = dct(transformed, type=kinds[axis], axis=axis, norm="ortho")
        transformed = transformed / eigenvalues
        for axis in reversed(axes):
            transformed = idct(transformed, type=kinds[axis], axis=axis, norm="ortho")
        if outlet_side < 0:
            transformed = np.flip(transformed, axis=mixed_axis)
        return transformed.ravel()

    return solve


def prepare_cut_source_expansion(network, *, outlet_axis=0, outlet_side=1, allow_signed=False,
                                 structured_preconditioner=False):
    """Displace carrier volume toward the selected horizontal outlet.

    This potential flow uses zero perturbation pressure at the outlet and
    zero additional normal flux at the other boundaries. The resulting
    flux divergence is the prescribed volumetric source, per fluid piece.
    The optional preconditioner combines a Cartesian pressure inverse with
    a diagonal term on the exact cut network, including split cells.
    """
    net = network
    if outlet_axis not in (0, 1):
        raise ValueError("Choose a horizontal outlet axis")
    if outlet_side not in (-1, 1):
        raise ValueError("Outlet side must be -1 or 1")
    out = (net.boundary_axes == outlet_axis) & (net.boundary_side == outlet_side)
    nodes = net.boundary_nodes[out]
    conductance = net.boundary_area_m2[out] / (.5 * net.grid.spacing_m[outlet_axis])
    first, second = net.link_ends.T
    interior = net.link_area_m2 / net.link_distance_m
    solve = _regular_outlet_potential(net, outlet_axis, outlet_side)
    if solve is None:
        plan = prepare_cut_projection(net)
        _, anchors = np.unique(plan.components, return_index=True)
        has_outlet = np.isin(plan.components[anchors], plan.components[nodes])
        correction = np.bincount(nodes, weights=conductance, minlength=len(net.parent))
        correction[anchors[has_outlet]] -= 1.
        matrix = plan.matrix + sparse.diags(correction, format="csr")
        inverse_diagonal = 1. / matrix.diagonal()
        preconditioner = sparse.diags(inverse_diagonal, format="csr")
        if structured_preconditioner:
            cartesian_inverse = _rectangular_outlet_potential(net.grid, outlet_axis, outlet_side)
            cells = np.prod(net.grid.cells)

            def precondition(rhs):
                aggregated = np.bincount(net.parent, weights=rhs, minlength=cells)
                return cartesian_inverse(aggregated)[net.parent] + inverse_diagonal * rhs

            preconditioner = LinearOperator(matrix.shape, matvec=precondition, dtype=float)

        def solve(rate):
            if np.any((np.abs(np.bincount(plan.components, weights=rate)) > 1e-12) & ~has_outlet):
                raise ValueError("Vapor volume source has no pressure outlet")
            potential, status = cg(matrix, rate, M=preconditioner, rtol=1e-10, atol=1e-13, maxiter=5000)
            if status:
                raise RuntimeError(f"Cut-network source expansion failed to converge, status {status}")
            return potential

    def project(volume_rate_m3_s):
        rate = np.asarray(volume_rate_m3_s, dtype=float)
        if rate.shape != net.volume_m3.shape or not np.isfinite(rate).all() or (not allow_signed and np.any(rate < 0.)):
            raise ValueError("Provide a valid finite volumetric source per cut volume")
        potential = solve(rate)
        boundary = np.zeros_like(net.boundary_area_m2)
        boundary[out] = conductance * potential[nodes]
        return CutFlow(net, interior * (potential[first] - potential[second]), boundary)

    return project


def project_cut_source_expansion(network, volume_rate_m3_s, *, outlet_axis=0, outlet_side=1):
    """Project one vapor-volume source using the fixed network geometry."""
    return prepare_cut_source_expansion(network, outlet_axis=outlet_axis, outlet_side=outlet_side)(volume_rate_m3_s)


def project_cut_vertical_drift(network, vertical_flux_m3_s, pressure):
    """Project a candidate drift onto zero additional carrier divergence."""
    vertical = network.link_axes == 2
    raw = np.zeros_like(network.link_area_m2)
    raw[vertical] = vertical_flux_m3_s
    seed = CutFlow(network, raw, np.zeros_like(network.boundary_area_m2))
    adjustment = pressure(-seed.imbalance())
    return CutFlow(network, raw + adjustment.interior_m3_s, adjustment.boundary_out_m3_s)


def _diffusion_conductance(net, diffusivity_xyz_m2_s):
    left, right = net.link_ends.T
    axes = net.link_axes
    distances = net.link_distance_m
    conductance = np.zeros(len(axes))
    if len(diffusivity_xyz_m2_s) != 3:
        raise ValueError("Supply three directional diffusivities")
    for component, coefficient in enumerate(diffusivity_xyz_m2_s):
        coeff = np.asarray(coefficient, dtype=float)
        if not np.isfinite(coeff).all() or (coeff < 0.).any():
            raise ValueError("Directional diffusivities must be finite and nonnegative")
        links = axes == component
        if coeff.ndim:
            values = net.node_diffusivity(coeff)
            lower, upper = values[left[links]], values[right[links]]
            weight = net.link_left_weight
            if np.ndim(weight):
                weight = weight[links]
                resistance = (1. - weight) * upper + weight * lower
                coeff = np.divide(lower * upper, resistance, out=np.zeros_like(lower), where=resistance > 0.)
            else:
                coeff = np.divide(2. * lower * upper, lower + upper, out=np.zeros_like(lower),
                                  where=lower + upper > 0.)
        conductance[links] = net.link_area_m2[links] * coeff / distances[links]
    return conductance


def _exponential_conductance(volume_flux, diffusion_conductance):
    """Symmetric exchange for the Scharfetter-Gummel advection-diffusion flux."""
    magnitude = np.abs(volume_flux)
    conductance = diffusion_conductance.copy()
    active = (magnitude > 0.) & (conductance > 0.)
    q = magnitude[active]
    with np.errstate(over="ignore"):
        peclet = q / conductance[active]
    nonzero = peclet > 0.
    active[active] = nonzero
    peclet = peclet[nonzero]
    conductance[active] = q[nonzero] * np.exp(-peclet) / (-np.expm1(-peclet))
    return conductance


def _cut_face_rates(flow, conductance):
    net = flow.network
    left, right = net.link_ends.T
    positive = (np.maximum(0., flow.interior_m3_s) + conductance) / net.volume_m3[left]
    negative = (np.maximum(0., -flow.interior_m3_s) + conductance) / net.volume_m3[right]
    lost_rate = np.bincount(net.boundary_nodes, weights=np.maximum(0., flow.boundary_out_m3_s),
                           minlength=len(net.parent)) / net.volume_m3
    return positive, negative, lost_rate


def _exchange_rates(flow, diffusivity_xyz_m2_s, *, face_conductance=None):
    net = flow.network
    left, right = net.link_ends.T
    conductance = (_diffusion_conductance(net, diffusivity_xyz_m2_s)
                   if face_conductance is None else face_conductance)
    positive, negative, lost_rate = _cut_face_rates(flow, conductance)
    count = len(net.parent)
    outward = np.bincount(left, weights=positive, minlength=count) + np.bincount(right, weights=negative, minlength=count)
    outward += lost_rate
    influx = sparse.coo_matrix((np.r_[positive, negative], (np.r_[right, left], np.r_[left, right])),
                              shape=(count, count)).tocsr()
    return outward, influx, lost_rate


def cut_exchange_operator(flow, diffusivity_xyz_m2_s=(0., 0., 0.), *, face_conductance=None,
                          compile_flux=False):
    """Advance extensive quantities using a common physical face on both sides."""
    outward, influx, lost_rate = _exchange_rates(flow, diffusivity_xyz_m2_s, face_conductance=face_conductance)
    if compile_flux:
        from .fast_flux import advance_cut_exchange

        donors = influx.T.tocsr()
        donors.eliminate_zeros()

        def compiled(mass, dt):
            mass = np.asarray(mass, dtype=float)
            state = mass[:, None] if mass.ndim == 1 else mass
            update, loss = advance_cut_exchange(state, dt, outward, lost_rate,
                                                donors.indices, donors.indptr, donors.data)
            return (update[:, 0], loss[0]) if mass.ndim == 1 else (update, loss)

        return compiled, float(outward.max())

    def advance(mass, dt):
        shape = (len(outward),) + (1,) * (mass.ndim - 1)
        update = (1. - dt * outward.reshape(shape)) * mass + dt * (influx @ mass)
        return update, dt * (lost_rate @ mass)

    return advance, float(outward.max())


def steady_cut_tracer(flow, source_kg_s, diffusivity_xyz_m2_s=(0., 0., 0.), *,
                      face_conductance=None, transport_flux="upwind"):
    """Solve the steady tracer budget with zero-concentration inflow.

    The optional face conductance in m³/s supplies the diffusive exchange
    in place of the cell diffusivities. With transport_flux="exponential",
    combine that exchange with advection using the Scharfetter–Gummel flux.
    """
    from scipy.sparse.csgraph import breadth_first_order

    net = flow.network
    source = np.asarray(source_kg_s, dtype=float)
    if source.shape != net.volume_m3.shape or not np.isfinite(source).all() or (source < 0.).any():
        raise ValueError("Provide a finite nonnegative source rate for each fluid volume")
    if face_conductance is not None:
        face_conductance = np.asarray(face_conductance, dtype=float)
        if (face_conductance.shape != flow.interior_m3_s.shape
                or np.any(~np.isfinite(face_conductance) | (face_conductance < 0.))):
            raise ValueError("Supply finite nonnegative conductance per interior face")
    if transport_flux not in ("upwind", "exponential"):
        raise ValueError("Unknown cut-cell transport flux")
    if transport_flux == "exponential":
        if face_conductance is None:
            face_conductance = _diffusion_conductance(net, diffusivity_xyz_m2_s)
        face_conductance = _exponential_conductance(flow.interior_m3_s, face_conductance)
    outward, influx, lost_rate = _exchange_rates(flow, diffusivity_xyz_m2_s, face_conductance=face_conductance)
    mass = np.zeros_like(source)
    if source.any():
        # A supernode finds all reachable volumes in one directed traversal.
        # Empty disconnected recirculation regions must not make the solve singular.
        count = len(source)
        graph = sparse.bmat([[influx.T, sparse.csr_matrix((count, 1))],
                             [sparse.csr_matrix((source > 0.)[None, :]), sparse.csr_matrix((1, 1))]], format="csr")
        active = breadth_first_order(graph, count, return_predecessors=False)[1:]
        if not lost_rate[active].any():
            raise ValueError("Steady tracer source has no reachable outlet")
        diagonal = outward[active] * net.volume_m3[active]
        matrix = sparse.diags(diagonal) - influx[active][:, active].multiply(net.volume_m3[active])
        if len(active) < 12000:
            concentration = spsolve(matrix.tocsc(), source[active])
        else:
            preconditioner = spilu(matrix.tocsc(), drop_tol=1e-3, fill_factor=6.)
            # Scale the right-hand side so the absolute solver tolerance does
            # not dominate for small releases, such as wind-tunnel tracers.
            release_scale = source[active].max()
            concentration, status = gmres(matrix.tocsr(), source[active] / release_scale,
                                          M=LinearOperator(matrix.shape, matvec=preconditioner.solve),
                                          rtol=1e-9, atol=1e-12, restart=35, maxiter=100)
            if status:
                raise RuntimeError(f"Steady tracer iteration failed to converge, status {status}")
            concentration *= release_scale
        mass[active] = concentration * net.volume_m3[active]
        if not np.isfinite(mass).all() or np.min(mass) < -1e-10:
            raise RuntimeError("No finite, nonnegative steady tracer solution")
        mass = np.maximum(mass, 0.)
    return mass / net.volume_m3, float(lost_rate @ mass)


def run_cut_tracer(periods, sources, *, duration_s, output_interval_s, max_step_s,
                   receptors_xyz_m=(), export_field=True):
    """Transport passive tracer from exact release points through time-varying wind.

    Each period is (end time, CutFlow, x/y/z diffusivities). Each source is
    (site-local xyz, ReleaseHistory). The exact point selects a fluid piece
    on its own side of a partition, for both injection and observation.
    """
    periods, sources = tuple(periods), tuple(sources)
    limits = np.asarray([duration_s, output_interval_s, max_step_s])
    if not periods or not np.isfinite(limits).all() or np.min(limits) <= 0.:
        raise ValueError("Wind periods and positive finite time settings are required")
    ends = np.asarray([end for end, _, _ in periods], dtype=float)
    net = periods[0][1].network
    if (not np.isfinite(ends).all() or ends[0] <= 0. or ends[-1] < duration_s or np.any(np.diff(ends) <= 0.)
            or any(flow.network is not net for _, flow, _ in periods)):
        raise ValueError("Wind periods must cover the simulation on one unchanged cut network")
    if any(history.edges_s[-1] > duration_s for _, history in sources):
        raise ValueError("A source history extends beyond the simulation")
    nodes = np.asarray([net.node_at(point) for point, _ in sources], dtype=int)
    clocks = [np.asarray(history.edges_s) for _, history in sources]
    rates = [history.rates_kg_s for _, history in sources]
    sensors = np.asarray([net.node_at(point) for point in receptors_xyz_m], dtype=int)
    operators = [cut_exchange_operator(flow, mixing) for _, flow, mixing in periods]
    endpoint = np.r_[np.arange(output_interval_s, duration_s, output_interval_s), duration_s]
    bounds = np.column_stack((np.r_[0., endpoint[:-1]], endpoint))
    receptor_output = np.empty((len(bounds), len(sensors)))
    field = np.empty((len(bounds), *net.grid.cells[::-1])) if export_field else None
    mass = np.zeros(len(net.parent))
    emitted = lost = 0.
    for frame, (start, end) in enumerate(bounds):
        now = start
        integral = np.zeros_like(mass) if export_field else np.zeros(len(sensors))
        while now < end:
            index = np.searchsorted(ends, now, side="right")
            advance, outward = operators[index]
            allowance = min(max_step_s, .8 / outward) if outward else max_step_s
            stop = min(end, ends[index], now + allowance)
            feed_segments = [np.searchsorted(clock, now, side="right") for clock in clocks]
            for clock, i in zip(clocks, feed_segments, strict=True):
                if i < len(clock):
                    stop = min(stop, clock[i])
            dt = stop - now
            if dt <= 0.:
                raise RuntimeError("Cut-cell explicit step is below time precision")
            updated, flux_loss = advance(mass, dt)
            addition = np.array([dt * rate[i - 1] if 0 < i <= len(rate) else 0.
                                 for rate, i in zip(rates, feed_segments, strict=True)])
            np.add.at(updated, nodes, addition)
            emitted += addition.sum()
            lost += flux_loss
            average = mass + updated if export_field else mass[sensors] + updated[sensors]
            integral += .5 * dt * average
            mass = updated
            now = stop
        if export_field:
            concentration = integral / ((end - start) * net.volume_m3)
            field[frame] = net.cell_means(concentration)
            receptor_output[frame] = concentration[sensors]
        else:
            receptor_output[frame] = integral / ((end - start) * net.volume_m3[sensors])
    return CutTracerResult(bounds, receptor_output, field, float(emitted), float(mass.sum()), float(lost))
