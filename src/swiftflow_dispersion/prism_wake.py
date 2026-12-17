"""Diagnostic separated wakes and vertical scalar mixing for polygonal prisms."""

import numpy as np


def _trailing_edge(vertices, along, across):
    """Locate each ray's last intersection with the projected footprint."""
    v_along, v_across = vertices[:, 0], vertices[:, 1]
    ray = np.clip(across, v_across.min(), v_across.max())
    tail = np.full_like(across, -np.inf)
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0), strict=True):
        if abs(b[1] - a[1]) <= 1e-12:
            np.maximum(tail, np.where(abs(ray - a[1]) < 1e-12, max(a[0], b[0]), -np.inf), out=tail)
        else:
            fraction = (ray - a[1]) / (b[1] - a[1])
            valid = (fraction >= -1e-12) & (fraction <= 1. + 1e-12)
            np.maximum(tail, np.where(valid, a[0] + fraction * (b[0] - a[0]), -np.inf), out=tail)
    return along - tail, across - .5 * (v_across.min() + v_across.max()), .5 * np.ptp(v_across)


def _channel_resistance(xy, z, ambient, prisms):
    """Reduce cross-row wind where aligned high-aspect obstacles shelter one another."""
    weight_sum = np.zeros(ambient.shape[:-1])
    strongest = np.zeros_like(weight_sum)
    drag = np.zeros_like(ambient[..., :2])
    for prism in prisms:
        foot = np.asarray(prism["footprint_xy_m"], dtype=float)
        lower, roof = prism["z_bounds_m"]
        height = roof - lower
        edges = np.roll(foot, -1, axis=0) - foot
        i = np.argmax(np.linalg.norm(edges, axis=1))
        along = edges[i] / np.linalg.norm(edges[i])
        normal = np.array([-along[1], along[0]])
        basis = np.column_stack((along, normal))
        projected = foot @ basis
        length, width = np.ptp(projected, axis=0)
        shape_contrast = max(0., 1. - width / length)
        if shape_contrast <= 1e-12:
            continue
        distance = np.maximum(abs(xy @ basis - .5 * (projected.max(axis=0) + projected.min(axis=0)))
                              - .5 * np.array([length, width]), 0.)
        horizontal = np.exp(-.5 * np.sum((distance / (2. * height))**2, axis=-1))
        vertical = np.clip((roof + height - z) / height, 0., 1.) * (z >= lower)
        weight = horizontal * vertical[:, None, None]
        weight_sum += weight
        np.maximum(strongest, weight, out=strongest)
        drag += (weight * shape_contrast * (ambient[..., :2] @ normal))[..., None] * normal
    # Only the shared part of multiple shelter regions represents a channel.
    overlap = np.clip(weight_sum - strongest, 0., 1.)
    return drag * (overlap / np.maximum(1., weight_sum))[..., None]


def _tip_vortex_velocities(distance, lateral, height_above_base, height, half_width, roof_speed, stretch,
                           *, descend=False):
    """Return a downstream-growing, wall-tangent pair from a transverse streamfunction."""
    downstream = np.maximum(0., distance)
    width = half_width + .12 * downstream
    rotation_scale = .65 * height / (2. * np.pi)
    vertical_ratio = 1.
    if descend:
        vertical_ratio = np.maximum(.25, np.exp(-rotation_scale * downstream / (half_width * height)))
    vertical_scale = .5 * height * vertical_ratio
    y = lateral / width
    z = height_above_base / vertical_scale
    # Use a common axial origin across the section so curl construction remains solenoidal.
    build = -np.expm1(-downstream / half_width) * np.exp(-downstream / (5. * height * stretch))
    # Scale the streamfunction with its depth to avoid increasing crosswind speed as it descends.
    amplitude = roof_speed * rotation_scale * build * vertical_ratio
    envelope = amplitude * np.exp(-.5 * (y*y + z*z)) * (height_above_base >= 0.)
    across_velocity = envelope * y * z * (2. - z*z) / vertical_scale
    vertical_velocity = -envelope * (1. - y*y) * z*z / width
    return across_velocity, vertical_velocity


def _horseshoe_velocities(distance, lateral, height_above_base, height, half_width, roof_speed, layer_depth):
    """Seed the streamwise legs of a wall horseshoe vortex from a transverse streamfunction."""
    downstream = np.maximum(0., distance)
    offset = half_width + .12 * downstream
    width = .5 * offset
    right = (lateral - offset) / width
    left = (lateral + offset) / width
    right_lobe, left_lobe = np.exp(-.5*right**2), np.exp(-.5*left**2)
    lateral_shape = right_lobe - left_lobe
    lateral_slope = (-right*right_lobe + left*left_lobe) / width

    wall = np.exp(-.5 * (height_above_base / layer_depth)**2)
    outer = np.exp(-.5 * (height_above_base / width)**2)
    vertical_shape = (1. - wall) * outer
    vertical_slope = height_above_base * outer * (wall / layer_depth**2 - (1.-wall) / width**2)
    build = -np.expm1(-downstream/layer_depth) * np.exp(-downstream/(5.*height))
    strength = .65 * roof_speed * layer_depth**2 / height * build * (height_above_base >= 0.)
    return -strength*lateral_shape*vertical_slope, strength*lateral_slope*vertical_shape


def seed_prism_wakes(grid, ambient, direction, prisms, *, channel_resistance=False, scale_wake_by_aspect=False,
                    recirculation_depth_ratio=1., tip_vortices=False, tip_vortex_descent=False,
                    horseshoe_layer_ratio=None):
    """Return projected-footprint wake seeds and a vertical diffusivity increment.

    The incidence direction is horizontal. The separated roll uses the
    same dimensionless axial and vertical shapes as the existing box
    wake. Additional scalar diffusivity is local to the wake shear layer.
    It is proportional to an obstacle-scale mixing length and the local
    modeled velocity deficit. Subsequent flux projection enforces continuity.

    The optional aspect scaling uses the published cavity-length ratio
    relative to a cube while preserving the roll's streamfunction amplitude.
    The projected reattachment location remains a model result.
    The experimental depth ratio compresses the roll vertically at fixed
    peak axial perturbation and leaves the velocity deficit and diffusivity alone.
    The experimental tip-vortex pair induces downwash and has zero normal
    velocity at the prism base. Its amplitude follows the wake's deficit scale.
    With tip_vortex_descent enabled, that pair's vertical scale follows the
    characteristic downwash speed over the downstream advection time.
    The optional horseshoe layer ratio is the incoming boundary-layer depth
    relative to the prism height. It enables a separate pair near the base.
    """
    if not np.isfinite(recirculation_depth_ratio) or not 0. < recirculation_depth_ratio <= 1.:
        raise ValueError("Recirculation depth ratio must lie in (0, 1]")
    if horseshoe_layer_ratio is not None and (
        not np.isfinite(horseshoe_layer_ratio) or not 0. < horseshoe_layer_ratio <= 1.
    ):
        raise ValueError("Horseshoe boundary-layer depth ratio must lie in (0, 1]")
    direction = np.asarray(direction, dtype=float)
    if direction.shape != (3,) or not np.isfinite(direction).all() or direction[2] != 0.:
        raise ValueError("Prism wakes require a finite horizontal wind direction")
    if not np.any(direction):
        return ambient.copy(), np.zeros(grid.cells[::-1])
    direction = direction / np.linalg.norm(direction)
    cross = np.array([-direction[1], direction[0]])
    transform = np.column_stack((direction[:2], cross))
    x, y, z = grid.centers_xyz_m
    xx, yy = np.meshgrid(x, y)
    xy = np.stack((xx, yy), axis=-1)
    along, across = np.moveaxis(xy @ transform, -1, 0)
    profile = ambient[:, 0, 0] @ direction
    reduction = np.zeros(grid.cells[::-1])
    vertical_mixing = np.zeros_like(reduction)
    overlap = np.zeros_like(reduction)
    increment = np.zeros_like(ambient)
    transverse_increment = np.zeros_like(ambient) if tip_vortices or horseshoe_layer_ratio is not None else None
    for prism in prisms:
        lower, upper = prism["z_bounds_m"]
        height = upper - lower
        vertices = np.asarray(prism["footprint_xy_m"]) @ transform
        downstream, lateral, half_width = _trailing_edge(vertices, along, across)
        eta = (z[:, None, None] - lower) / height
        axial_distance = downstream / height
        stretch = 1.
        if scale_wake_by_aspect:
            width_ratio = 2. * half_width / height
            depth_ratio = np.ptp(vertices[:, 0]) / height
            stretch = 1.24 * width_ratio / (depth_ratio**.3 * (1. + .24 * width_ratio))
            axial_distance = axial_distance / stretch
        distance = np.maximum(0., downstream)
        spread = np.exp(-.5 * (lateral / (half_width + .12 * distance))**2)
        wake = .65 * spread * np.exp(-distance / (5 * height * stretch)
                                    - .5 * ((eta - .5) / (.5 + .08 * distance / height))**2)
        wake *= (downstream >= 0.) & (eta >= 0.)
        np.maximum(reduction, wake, out=reduction)

        phase = np.pi * np.where(axial_distance < 1., np.clip(axial_distance, 0., 1.),
                                 np.clip((4. - axial_distance) / 3., 0., 1.))
        axial = (1. - np.cos(phase)) / 2.
        axial_slope = (np.pi / 2.) * np.sin(phase) * np.where(axial_distance < 1., 1., -1./3.) / stretch
        roll_eta = eta / recirculation_depth_ratio
        phase = np.pi * np.where(roll_eta < 1., np.clip(roll_eta, 0., 1.), np.clip((3. - roll_eta) / 2., 0., 1.))
        vertical = (1. - np.cos(phase)) / 2.
        vertical_slope = (np.pi / 2.) * np.sin(phase) * np.where(roll_eta < 1., 1., -.5)
        cross_weight = np.exp(-.5 * (lateral / half_width)**2)
        roof_speed = max(0., float(np.interp(upper, z, profile)))
        scale = (2. / np.pi) * roof_speed
        increment -= (scale * cross_weight * axial * vertical_slope)[..., None] * direction
        increment[..., 2] += scale * cross_weight * axial_slope * vertical * recirculation_depth_ratio
        overlap += cross_weight * ((axial_distance > 0.) & (axial_distance < 4.)) * ((roll_eta >= 0.) & (roll_eta < 3.))
        shear_layer = np.exp(-.5 * ((eta - 1.) / .35)**2)
        np.maximum(vertical_mixing, .15 * height * roof_speed * wake * shear_layer, out=vertical_mixing)
        if tip_vortices:
            side, vertical = _tip_vortex_velocities(
                along - vertices[:, 0].max(), lateral, z[:, None, None] - lower,
                height, half_width, roof_speed, stretch, descend=tip_vortex_descent,
            )
            transverse_increment[..., :2] += side[..., None] * cross
            transverse_increment[..., 2] += vertical
        if horseshoe_layer_ratio is not None:
            side, vertical = _horseshoe_velocities(
                along - vertices[:, 0].max(), lateral, z[:, None, None] - lower,
                height, half_width, roof_speed, horseshoe_layer_ratio * height,
            )
            transverse_increment[..., :2] += side[..., None] * cross
            transverse_increment[..., 2] += vertical
    seed = ambient * (1. - reduction[..., None]) + increment / np.maximum(1., overlap)[..., None]
    if transverse_increment is not None:
        seed += transverse_increment
    if channel_resistance:
        seed[..., :2] -= _channel_resistance(xy, z, ambient, prisms)
    return seed, vertical_mixing

