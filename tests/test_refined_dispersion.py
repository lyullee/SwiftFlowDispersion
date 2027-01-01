import numpy as np
import pytest

from swiftflow_dispersion.cut_geometry import rasterize_prisms
from swiftflow_dispersion.plume import PlumeCoupling
from swiftflow_dispersion.refined_cut import build_refined_cut_network
from swiftflow_dispersion.refined_dispersion import prepare_refined_dispersion
from swiftflow_dispersion.refined_monitor import RefinedCloudMonitor
from swiftflow_dispersion.transport import CartesianGrid, ReleaseHistory


def test_prepared_winds_reuse_and_threshold_monitor_for_elevated_patch():
    coarse = CartesianGrid((6, 6, 5), (1.,) * 3)
    fine = CartesianGrid((4, 4, 4), (.5,) * 3)
    net = build_refined_cut_network(coarse, rasterize_prisms(coarse),
                                   fine, rasterize_prisms(fine), (2, 2, 1))
    prepared = prepare_refined_dispersion(
        net, [(0., 1., 270.), (.23, 1., 180.), (.54, 1., -90.)],
        reference_height_m=2., roughness_m=.02, mixing_speed_m_s=1.,
    )
    assert prepared.carrier_schedule[-1][1] is prepared.initial_flow
    z = net.leaf_centers_m[:, 2]
    np.testing.assert_allclose(prepared.diffusivity_m2_s, .16 * z / np.log1p(2. / .02))

    def diagnose(mass, cold):
        return 100 * mass, np.full_like(mass, 293.), np.full_like(mass, 1.2)

    xyz = (2.25, 2.25, 1.25)
    monitor = RefinedCloudMonitor(net, diagnose, xyz)
    settings = dict(diagnose=diagnose, ambient_density_kg_m3=1.2, ambient_temperature_k=293.,
                    coupling=PlumeCoupling(buoyancy_length_m=1., buoyancy_model="mixture_inertia"), duration_s=1.,
                    output_interval_s=.25, max_step_s=.14)
    means = []
    for rate in (.2, .3, .2):
        source = [(xyz, ReleaseHistory((0., .71), (rate,)), 293.)]
        model = prepared.run(source, frame_observer=monitor, **settings)
        assert model.plume.emitted[0] == pytest.approx(.71 * rate)
        means.append(model.plume.means)
    np.testing.assert_array_equal(means[0], means[-1])
    assert [s.time_s for s in monitor.snapshots[:4]] == [.25, .5, .75, 1.]
    assert monitor.snapshots[0].volumes_m3[1] > 0.
    assert monitor.snapshots[:4] == monitor.snapshots[-4:]

    state = np.zeros((len(net.parent), 3))
    state[net.node_at((2.5, 2.5, .5)), 0] = 1.
    monitor(1.25, state)
    assert monitor.snapshots[-1].contacted_boundaries == ((), ())
    east = net.node_at((5.5, 2.5, 2.5))
    state[east, 0] = 1.
    monitor(1.5, state)
    assert monitor.snapshots[-1].contacted_boundaries == (("east",), ("east",))


@pytest.mark.parametrize("history", [[], [(.1, 1., 0.)], [(0., -1., 0.)], [(0., 1., 0.)] * 2])
def test_prepared_wind_rejects_an_invalid_calendar(history):
    coarse = CartesianGrid((4, 4, 3), (1.,) * 3)
    fine = CartesianGrid((2, 2, 2), (.5,) * 3)
    net = build_refined_cut_network(coarse, rasterize_prisms(coarse),
                                   fine, rasterize_prisms(fine), (1, 1, 0))
    with pytest.raises(ValueError, match="Wind history"):
        prepare_refined_dispersion(net, history, reference_height_m=2., roughness_m=.02, mixing_speed_m_s=1.)
