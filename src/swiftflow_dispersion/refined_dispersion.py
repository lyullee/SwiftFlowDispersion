"""Reusable projected wind histories for two-level facility dispersion."""
from dataclasses import dataclass

import numpy as np

from .cut_transport import CutFlow, prepare_cut_projection, project_cut_node_flow
from .mixing import neutral_surface_diffusivity
from .refined_cut import RefinedCutNetwork
from .subcycled_cut import run_subcycled_cut_plume
from .wind import inflow_field


@dataclass(frozen=True)
class PreparedRefinedDispersion:
    """A fixed cut mesh, piecewise-steady flow, and neutral diffusivity."""

    initial_flow: CutFlow
    carrier_schedule: tuple[tuple[float, CutFlow], ...]
    diffusivity_m2_s: np.ndarray

    @property
    def network(self):
        return self.initial_flow.network

    def run(self, sources, *, diagnose, ambient_density_kg_m3, ambient_temperature_k, coupling,
            duration_s, output_interval_s, max_step_s, monitored_fine_links=(),
            compile_flux=False, parallel_flux=False, frame_observer=None):
        """Start a fresh local-clock calculation using this prepared facility."""
        return run_subcycled_cut_plume(
            self.initial_flow, sources, diagnose=diagnose, ambient_density_kg_m3=ambient_density_kg_m3,
            ambient_temperature_k=ambient_temperature_k, coupling=coupling, duration_s=duration_s,
            output_interval_s=output_interval_s, max_step_s=max_step_s,
            diffusivity_xyz_m2_s=(self.diffusivity_m2_s,) * 3, carrier_schedule=self.carrier_schedule,
            monitored_fine_links=monitored_fine_links, compile_flux=compile_flux, parallel_flux=parallel_flux,
            frame_observer=frame_observer,
        )


def prepare_refined_dispersion(network, wind_history, *, reference_height_m, roughness_m, mixing_speed_m_s):
    """Project (start seconds, m/s, wind-from degrees) segments on one mesh.

    The first segment starts at zero. Bearings are in grid coordinates (+x east,
    +y north). The fixed mixing speed sets isotropic neutral diffusivity over the
    entire run. Geometry, projections and diffusion can be reused for new sources.
    """
    if not isinstance(network, RefinedCutNetwork):
        raise ValueError("Refined dispersion requires a two-level cut network")
    weather = np.asarray(tuple(wind_history), dtype=float)
    if (weather.ndim != 2 or weather.shape[1] != 3 or len(weather) == 0
            or not np.isfinite(weather).all() or weather[0, 0] != 0.
            or np.any(np.diff(weather[:, 0]) <= 0.) or np.any(weather[:, 1] < 0.)):
        raise ValueError("Wind history requires increasing (time, speed, bearing) rows starting at zero")

    coarse, fine = network.coarse, network.fine
    coarse_indices = coarse.parent[network.coarse_to_node >= 0] // np.prod(coarse.grid.cells[:2])
    fine_indices = fine.parent // np.prod(fine.grid.cells[:2])
    levels = ((coarse.grid, coarse_indices, 0.), (fine.grid, fine_indices, network.lower_m[2]))

    coefficients = []
    for grid, indices, height_offset in levels:
        vertical = neutral_surface_diffusivity(
            grid, mixing_speed_m_s, reference_height_m, roughness_m, height_offset_m=height_offset,
        )[2]
        coefficients.append(vertical[indices, 0, 0])
    _, first_nodes = np.unique(network.parent, return_index=True)
    diffusion = np.concatenate(coefficients)[first_nodes]
    diffusion.setflags(write=False)

    plan = prepare_cut_projection(network)
    flows = {}
    timeline = []
    for start, speed, bearing in weather:
        key = (speed, bearing % 360.)
        if key not in flows:
            profiles = []
            for grid, indices, height_offset in levels:
                profile, _ = inflow_field(
                    grid, *key, reference_height_m, roughness_m, profile_only=True, height_offset_m=height_offset,
                )
                profiles.append(profile[indices])
            seed = np.concatenate(profiles)
            boundary = seed[network.boundary_nodes, network.boundary_axes]
            flows[key] = project_cut_node_flow(network, seed, boundary, plan=plan)
        timeline.append((float(start), flows[key]))
    return PreparedRefinedDispersion(timeline[0][1], tuple(timeline[1:]), diffusion)
