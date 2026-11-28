"""JAX_XACRO_ARGS: the stack's one camera-mount setting (jax_common.xacro_args)."""
import pytest

from jax_common import xacro_args


def test_parse():
    assert xacro_args.parse("") == {} and xacro_args.parse(None) == {} and xacro_args.parse("  ") == {}
    assert xacro_args.parse("camera_mount:=holder camera_pitch_deg:=55") == {"camera_mount": "holder",
                                                                            "camera_pitch_deg": "55"}
    assert xacro_args.parse("camera_xyz:=0.1 -0.2 1.3 camera_parent:=base_link") == {
        "camera_xyz": "0.1 -0.2 1.3", "camera_parent": "base_link"}             # values may hold spaces
    assert xacro_args.parse("camera_rpy:='0 1.13 -1.57'") == {"camera_rpy": "0 1.13 -1.57"}


@pytest.mark.parametrize("text", ["camera_mount=holder", "holder", "camera_pich_deg:=55",
                                  "camera_mount:=holder cam:=1"])
def test_parse_refuses_what_would_silently_give_the_defaults(text):
    with pytest.raises(ValueError):
        xacro_args.parse(text)


def test_from_env():
    assert xacro_args.from_env({}) == {}
    assert xacro_args.from_env({"JAX_XACRO_ARGS": "camera_mount:=holder"}) == {"camera_mount": "holder"}
