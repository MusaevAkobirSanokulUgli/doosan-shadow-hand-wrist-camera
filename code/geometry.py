"""Frame convention: T_A_B maps column points from B into A, metres and radians."""

import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]


def T(p=(0, 0, 0), R=None):
    t = np.eye(4)
    t[:3, 3] = p
    if R is not None:
        t[:3, :3] = R
    return t


def rot(axis, angle):
    return Rot.from_euler(axis, angle).as_matrix()


def xyz(t):
    return t[:3, 3]


def err(a, b):
    return np.r_[xyz(a) - xyz(b), Rot.from_matrix(a[:3, :3] @ b[:3, :3].T).as_rotvec()]


def inv(t):
    return T(-t[:3, :3].T @ xyz(t), t[:3, :3].T)


def project(t, pts):
    return pts @ t[:3, :3].T + xyz(t)


joints = json.loads((ROOT / "isaac_sim/joints.json").read_text())
import xml.etree.ElementTree as ET

XML = ET.parse(ROOT / "isaac_sim/m1013/m1013.xml").find("worldbody")


def vec(e, k, default="0 0 0"):
    return np.fromstring(e.get(k, default), sep=" ")


def matrix(e):
    return Rot.from_quat(np.roll(vec(e, "quat", "1 0 0 0"), -1)).as_matrix()


ARM = []
for i, link in enumerate(XML.iter("body")):
    jj = link.find("joint")
    name = jj.get("name")
    ARM.append(name)
    assert np.array_equal(vec(jj, "axis"), [0, 0, 1])
    joints[name] = [
        i,
        i + 1,
        vec(link, "pos"),
        Rot.from_matrix(matrix(link)).as_quat(),
        [0] * 3,
        [0, 0, 0, 1],
        np.degrees(vec(jj, "range")),
    ]
DIGITS = ["FF", "MF", "RF", "LF", "TH"]
HAND = [
    f"robot0_{d}J{i}"
    for d in DIGITS
    for i in range(4 if d in ["LF", "TH"] else 3, -1, -1)
]
limits = np.radians([joints[n][-1] for n in ARM + HAND]).T
frames = {
    n: (T(a, Rot.from_quat(b).as_matrix()), inv(T(c, Rot.from_quat(d).as_matrix())))
    for n, (_, __, a, b, c, d, ___) in joints.items()
}


def joint(n, q):
    a, b = frames[n]
    return a @ T(R=rot("z" if n in ARM else "x", q)) @ b


def fk(q):
    t = np.eye(4)
    for n, v in zip(ARM, q):
        t = t @ joint(n, v)
    return t


def ik(target, initial):
    r = least_squares(
        lambda q: err(fk(q), target),
        initial,
        bounds=limits[:, :6],
        gtol=1e-10,
        max_nfev=100,
    )
    if np.linalg.norm(r.fun) > 0.0001:
        raise ValueError(f"unreachable {xyz(target)}, {r.fun}")
    return r.x


R_WP = np.array([[0.0, 0, 1], [0, -1, 0], [1, 0, 0]])
F_P = T([0, 0, 0.026])
G = np.array([0.0, -0.045, 0.084])


def grasp(target):
    return T(target - R_WP @ G, R_WP) @ inv(F_P)


MASTER = T([0.63, 0.03, 0.72], np.diag([1.0, -1.0, -1.0]) @ rot("z", -np.pi / 2))
BOARD = np.array([0.78, 0.03, 0.229])


MOUNT = json.loads((ROOT / "isaac_sim/wrist.json").read_text())


def mount(case):
    dx, dy, pitch = MOUNT["cases_delta_mm_deg"][case]
    return T(
        (np.array(MOUNT["xyz_mm"]) + [dx, dy, 0]) * 0.001,
        rot("x", -np.deg2rad(MOUNT["tilt_toward_dorsum_deg"] + pitch))
        @ rot("z", np.deg2rad(MOUNT["camera_roll_deg"])),
    )
