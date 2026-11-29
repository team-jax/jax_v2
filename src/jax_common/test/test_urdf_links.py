"""jax_common.urdf_links: a wrong link name must be named, with the right candidates (the _1 / _3 suffixes differ per model)."""
import pytest

from jax_common import urdf_links


def urdf(*joints, links=("base_link", "Head_1", "NECK", "Shoulder_Roll", "camera_link")):
    body = "".join(f'<link name="{n}"/>' for n in links)
    body += "".join(f'<joint name="{n}" type="fixed"><parent link="{p}"/><child link="{c}"/></joint>' for n, p, c in joints)
    return f'<robot name="r">{body}</robot>'


def test_good_model_passes():
    urdf_links.check(urdf(("a", "base_link", "Head_1"), ("b", "Head_1", "camera_link")))


@pytest.mark.parametrize("wrong,meant", [("Head_3", "Head_1"), ("Head", "Head_1"), ("NECK_1", "NECK"),
                                         ("Shoulder_Roll_3", "Shoulder_Roll")])
def test_wrong_suffix_names_the_joint_the_link_and_the_candidate(wrong, meant):
    with pytest.raises(ValueError) as e:
        urdf_links.check(urdf(("camera_joint", wrong, "camera_link")))
    assert "camera_joint" in str(e.value) and f"'{wrong}'" in str(e.value) and f"'{meant}'" in str(e.value)
    assert "_3" in str(e.value) and "_1" in str(e.value)            # says the suffixes differ between the models


def test_unrelated_name_lists_no_candidate():
    with pytest.raises(ValueError) as e:
        urdf_links.check(urdf(("camera_joint", "Torso", "camera_link")))
    assert "'Torso'" in str(e.value) and "did you mean" not in str(e.value)


def test_finger_names_are_not_confused():
    """Finger_1_1 (robot_v3) and Finger_1_2 share no suffix rule: dropping one suffix must not hit another finger."""
    assert urdf_links.candidates("Finger_1_1_3", {"Finger_1_1", "Finger_1_2", "Finger_3_1"}) == ["Finger_1_1"]
    assert urdf_links.candidates("Finger_1_1", {"Finger_1_1_3", "Finger_1_2_3", "Finger_2_1_3"}) == ["Finger_1_1_3"]
