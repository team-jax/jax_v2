"""preset.json: servo zeros measured on the real robot, on top of joints.yaml (docs/.../2026-11-29-servo-calibration-design.md)."""
import json
import os

import pytest

from jax_common import preset
from jax_common.joints import JointTable, with_zero

TABLE = os.path.join(os.path.dirname(__file__), "..", "config", "joints.yaml")


@pytest.fixture
def table():
    return JointTable.load(TABLE)


def test_with_zero_recomputes_the_limit(table):
    f_rot = table.by_motor("servo", 6)
    assert f_rot.zero_deg == 175 and f_rot.limit_deg == (-175.0, 0.0)
    j = with_zero(f_rot, 168.0)
    assert j.zero_deg == 168.0 and j.limit_deg == (-168.0, 0.0) and j.joint == f_rot.joint
    assert with_zero(j, 175.0).limit_deg == (-175.0, 0.0)            # from the raw limit, not the last effective one
    tip = with_zero(table.by_motor("servo", 3), 12.0)
    assert tip.limit_deg == (0.0, 90.0)


@pytest.mark.parametrize("zero", [-0.1, 180.1, float("nan"), float("inf")])
def test_with_zero_refuses(table, zero):
    with pytest.raises(ValueError):
        with_zero(table.by_motor("servo", 0), zero)


def test_save_load_round_trip(table, tmp_path):
    p = str(tmp_path / "preset.json")
    zeros = {i: table.by_motor("servo", i).zero_deg for i in range(10)}
    zeros[2], zeros[6] = 91.5, 172.0
    preset.save(p, zeros, table)
    assert preset.load(p, table) == zeros
    doc = json.load(open(p))
    assert doc["servo"]["2"] == {"name": "F3_1", "joint": "rotation_base_to_finger_3_1", "zero_deg": 91.5}
    preset.save(p, {**zeros, 0: 88.0}, table)                  # the file before is kept
    assert preset.load(p + ".bak", table)[0] == 90.0 and preset.load(p, table)[0] == 88.0


def test_no_file_means_the_table(table, tmp_path):
    want = {i: table.by_motor("servo", i).zero_deg for i in range(10)}
    assert preset.load("", table) == want and preset.load(str(tmp_path / "none.json"), table) == want


@pytest.mark.parametrize("break_it,why", [
    (lambda d: d["servo"]["1"].update(joint="finger_1_1_to_finger_1_2"), "servo 1"),      # made for another wiring table
    (lambda d: d["servo"].pop("7"), "servo 7"),
    (lambda d: d["servo"]["4"].update(zero_deg=190), "servo 4"),
    (lambda d: d["servo"]["4"].update(zero_deg="90"), "servo 4"),
    (lambda d: d["servo"]["4"].update(zero_deg=True), "servo 4"),
    (lambda d: d.pop("format"), "format"),
    (lambda d: d["servo"].update({"10": {}}), "servo 10"),
])
def test_a_bad_file_is_refused_and_names_the_entry(table, tmp_path, break_it, why):
    p = str(tmp_path / "preset.json")
    preset.save(p, {i: table.by_motor("servo", i).zero_deg for i in range(10)}, table)
    doc = json.load(open(p))
    break_it(doc)
    json.dump(doc, open(p, "w"))
    with pytest.raises(ValueError, match=why):
        preset.load(p, table)


def test_not_json(table, tmp_path):
    p = tmp_path / "preset.json"
    p.write_text("{")
    with pytest.raises(ValueError, match="preset.json"):
        preset.load(str(p), table)


def test_save_refuses_bad_zeros_and_keeps_the_file(table, tmp_path):
    p = str(tmp_path / "preset.json")
    zeros = {i: table.by_motor("servo", i).zero_deg for i in range(10)}
    preset.save(p, zeros, table)
    for bad in ({**zeros, 0: 181.0}, {0: 90.0}):
        with pytest.raises(ValueError):
            preset.save(p, bad, table)
    assert preset.load(p, table) == zeros
