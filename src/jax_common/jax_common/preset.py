"""preset.json: the servo zeros measured on the real robot, on top of joints.yaml (no rebuild needed).

Written by the web page's servo calibration, read by finger_node / servo_node at every /init (robot.launch.py only; the
simulator has no servo errors to correct). The file names each servo's joint: one made for another wiring table is
refused instead of driving the wrong finger. Env JAX_PRESET = its path (docker/compose.yaml, scripts/web.sh).
"""
import json
import os
import time

from jax_common.joints import with_zero

ENV = "JAX_PRESET"
FORMAT = "jax servo preset 1"


def _servos(table):
    return sorted((j for j in table.joints if j.kind == "servo"), key=lambda j: j.id)


def load(path, table):
    """{servo id: zero_deg}: the file's, or the table's when there is no path / no file. ValueError naming the entry."""
    servos = _servos(table)
    if not path or not os.path.exists(path):
        return {j.id: j.zero_deg for j in servos}
    try:
        with open(path) as f:
            doc = json.load(f)
        entries = doc["servo"] if doc.get("format") == FORMAT else None
    except (OSError, ValueError, AttributeError, KeyError) as e:
        raise ValueError(f"{path}: {e!r}")
    if not isinstance(entries, dict):
        raise ValueError(f"{path}: not a servo preset (format must be {FORMAT!r})")
    extra = sorted(set(entries) - {str(j.id) for j in servos})
    if extra:
        raise ValueError(f"{path}: servo {extra[0]} is not in the joint table")
    out = {}
    for j in servos:
        e = entries.get(str(j.id))
        if not isinstance(e, dict):
            raise ValueError(f"{path}: servo {j.id} ({j.name}) is missing")
        if e.get("joint") != j.joint:
            raise ValueError(f"{path}: servo {j.id} is {e.get('joint')!r} there but {j.joint!r} in the joint table "
                             "(made for another wiring): calibrate again")
        z = e.get("zero_deg")
        if isinstance(z, bool) or not isinstance(z, (int, float)):
            raise ValueError(f"{path}: servo {j.id}: zero_deg must be a number, got {z!r}")
        out[j.id] = with_zero(j, float(z)).zero_deg
    return out


def save(path, zeros, table):
    """Write all servos' zeros (ValueError before anything is written); the file before becomes <path>.bak."""
    servos = _servos(table)
    if set(zeros) != {j.id for j in servos}:
        raise ValueError(f"zeros for servos {sorted(zeros)}, expected {[j.id for j in servos]}")
    doc = {"format": FORMAT, "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
           "servo": {str(j.id): {"name": j.name, "joint": j.joint, "zero_deg": with_zero(j, zeros[j.id]).zero_deg}
                     for j in servos}}
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(path):
        os.replace(path, path + ".bak")
    os.replace(tmp, path)
    try:                                  # written as root in a container: give it to the folder's owner
        st = os.stat(os.path.dirname(os.path.abspath(path)))
        for p in (path, path + ".bak"):
            if os.path.exists(p):
                os.chown(p, st.st_uid, st.st_gid)
    except OSError:
        pass
