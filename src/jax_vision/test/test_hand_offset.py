"""The hand's offset from a depth image (jax_vision.hand_offset), on points sampled from the model itself."""
import os

import numpy as np
import pytest
from ament_index_python.packages import get_package_share_directory

from jax_vision.hand_offset import HandModel, hand_offset, table_distance

Q = np.zeros(14)
Q[:7] = np.radians([-16.8, 0.0, 1.5, 58.5, -5.4, 39.5, 3.7])
Q[9], Q[12] = np.radians(-170.0), np.radians(-30.0)
CAM = np.array([0.0, -0.13, 1.34])


@pytest.fixture(scope="module")
def surface():
    share = os.path.join(get_package_share_directory("jax_description"), "robot_v3")
    return HandModel(os.path.join(share, "urdf", "JAXV3_Assembly.urdf"),
                     os.path.join(share, "meshes", "JAXV3_Assembly")).at(Q)


def seen(surface, offset, n=500, noise=0.002, seed=1):
    """What the camera sees: the nearest point per 3 mm cell of the view, offset away from the model, noisy."""
    v = surface - CAM
    cell = np.round(v[:, :2] / v[:, 2:] / 0.005).astype(int)
    keep = {}
    for i in np.argsort(np.linalg.norm(v, axis=1)):
        keep.setdefault(tuple(cell[i]), i)
    rng = np.random.default_rng(seed)
    P = surface[rng.permutation(list(keep.values()))[:n]]
    return P - np.asarray(offset) + rng.normal(0, noise, P.shape)


@pytest.mark.parametrize("off", [(0, 0, 0), (0.030, 0.005, 0.003), (0.013, 0.010, -0.004), (-0.02, 0.01, 0.0)])
def test_offset_is_found(surface, off):
    t, why = hand_offset(seen(surface, off), surface, 0.70)
    assert t is not None and np.allclose(t, off, atol=0.004), (t, why)


def test_refused_when_too_little_or_something_else_is_seen(surface):
    t, why = hand_offset(seen(surface, (0, 0, 0), n=60), surface, 0.70)
    assert t is None and "too little" in why
    rng = np.random.default_rng(0)
    box = rng.uniform(surface.min(0) - 0.05, surface.max(0) + 0.05, (500, 3))
    t, why = hand_offset(box, surface, 0.70)
    assert t is None and "does not fit" in why


def test_the_cube_and_the_table_are_not_the_hand(surface):
    P, c = seen(surface, (0.02, 0.0, 0.0)), np.array([surface[:, 0].mean(), surface[:, 1].min() - 0.02])
    rng = np.random.default_rng(2)
    cube = np.c_[c + rng.uniform(-0.025, 0.025, (400, 2)), rng.uniform(0.75, 0.80, 400)]
    table = np.c_[c + rng.uniform(-0.2, 0.2, (3000, 2)), rng.normal(0.70, 0.002, 3000)]
    t, why = hand_offset(np.vstack((P, cube, table)), surface, 0.70, cube_xy=c)
    assert t is not None and np.allclose(t, (0.02, 0, 0), atol=0.006), (t, why)


def test_table_distance_is_the_most_common_height():
    rng = np.random.default_rng(0)
    table = np.c_[rng.uniform(-0.5, 0.5, (4000, 2)), rng.normal(0.750, 0.002, 4000)]
    things = np.c_[rng.uniform(-0.5, 0.5, (1500, 2)), rng.uniform(0.76, 0.84, 1500)]
    assert table_distance(np.vstack((table, things))) == pytest.approx(0.4625, abs=0.002)
    assert table_distance(table[:100]) is None


def test_cables_over_the_hand_do_not_spoil_it(surface):
    """Real robot: up to 40 % of the points were the servo cables, 2-8 cm over the hand."""
    P, rng = seen(surface, (0.021, -0.001, 0.006)), np.random.default_rng(4)
    i = rng.integers(len(P), size=300)
    cables = P[i] + np.c_[rng.normal(0, 0.015, (300, 2)), rng.uniform(0.03, 0.06, 300)]
    t, why = hand_offset(np.vstack((P, cables)), surface, 0.70)
    assert t is not None and np.allclose(t, (0.021, -0.001, 0.006), atol=0.006), (t, why)
