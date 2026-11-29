"""Check that every joint of a rendered robot model names a link that exists.

Link names end differently per model (team note, 2026-11-29: when something is not recognised, suspect the link name
first): robot_v3 (the arm this stack uses) has no suffix (Shoulder_Roll), its 1109 original ends in _1
(Shoulder_Roll_1), robot_v4's arm ends in _3 (Shoulder_Roll_3), robot_v4's neck and head are Neck_base_1_1,
Neck_base_2_1, NECK and Head_1. robot_state_publisher refuses a dangling joint by itself; the simulator and the
web page read the model without it and call check().
"""
import xml.etree.ElementTree as ET

SUFFIXES = ("_1", "_3")


def candidates(name, links):
    """The links that `name` may have been meant to be: the same name with a suffix added, dropped or swapped."""
    stems = {name} | {name[:-len(s)] for s in SUFFIXES if name.endswith(s)}
    same = {name + s for s in SUFFIXES} | stems | {stem + s for stem in stems - {name} for s in SUFFIXES}
    return sorted((same - {name}) & set(links))


def check(urdf_text):
    """ValueError naming the first joint whose parent or child link the model does not have."""
    root = ET.fromstring(urdf_text)
    links = {link.get("name") for link in root.findall("link")}
    for joint in root.findall("joint"):
        for end in ("parent", "child"):
            link = joint.find(end).get("link")
            if link not in links:
                near = candidates(link, links)
                hint = f"; did you mean {' or '.join(repr(n) for n in near)}?" if near else ""
                raise ValueError(f"joint {joint.get('name')}: {end} link '{link}' is not in the model{hint} "
                                 "(suffixes differ per model: robot_v3 none, its 1109 original _1, robot_v4's arm _3, "
                                 "robot_v4's head Head_1)")
