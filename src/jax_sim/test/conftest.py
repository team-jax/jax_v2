import os

import pytest

from jax_common.joints import JointTable

TABLE = os.path.join(os.path.dirname(__file__), "..", "..", "jax_common", "config", "joints.yaml")


@pytest.fixture
def table():
    return JointTable.load(TABLE)
