"""Neutral surface-layer scalar diffusivity."""

import numpy as np


def neutral_surface_diffusivity(grid, speed_m_s, reference_height_m, roughness_m, *,
                                schmidt=1.0, horizontal_ratio=1.0, horizontal_at_reference=None,
                                compact_horizontal=False, height_offset_m=0.):
    """Return x,y,z cell diffusivities for a flat, neutral surface layer.

    Kz = kappa*u_star*z/Sc follows the neutral surface-layer scaling. The
    horizontal ratio is a separate modeling assumption, especially in a wake.
    """
    inputs = (speed_m_s, reference_height_m, roughness_m, schmidt, horizontal_ratio, height_offset_m)
    if (not np.isfinite(inputs).all() or min(reference_height_m, roughness_m, schmidt) <= 0
            or min(speed_m_s, horizontal_ratio, height_offset_m) < 0):
        raise ValueError("Invalid neutral mixing inputs")
    kappa = 0.4
    friction_speed = kappa * speed_m_s / np.log1p(reference_height_m / roughness_m)
    z = grid.centers_xyz_m[2] + height_offset_m
    layers = (kappa * friction_speed / schmidt * z)[:, None, None]
    vertical = np.broadcast_to(layers, grid.cells[::-1])
    if horizontal_at_reference is not None:
        horizontal = np.asarray(horizontal_at_reference, dtype=float)
        if horizontal.shape != (2,) or not np.isfinite(horizontal).all() or np.any(horizontal < 0):
            raise ValueError("Expected finite, nonnegative x and y diffusivities")
        scale = (z / reference_height_m)[:, None, None]
        if compact_horizontal:
            return (np.broadcast_to(horizontal[0] * scale, grid.cells[::-1]),
                    np.broadcast_to(horizontal[1] * scale, grid.cells[::-1]), vertical)
        full_scale = np.broadcast_to(scale, grid.cells[::-1])
        return horizontal[0] * full_scale, horizontal[1] * full_scale, vertical
    horizontal = (np.broadcast_to(layers * horizontal_ratio, grid.cells[::-1])
                  if compact_horizontal else vertical * horizontal_ratio)
    return horizontal, horizontal, vertical
