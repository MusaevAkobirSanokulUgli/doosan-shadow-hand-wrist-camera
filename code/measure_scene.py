"""Read only. Static render-mesh dimensions are pose-specific, not manufacturing drawings.
Run with OpenUSD (usd-core) after linking the Shadow Hand library.
"""

import json
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom

root = Path(__file__).resolve().parents[1]
stage = Usd.Stage.Open(str(root / "isaac_sim/scene.usdc"))
unit = UsdGeom.GetStageMetersPerUnit(stage) * 1000
assert unit == 1000 and UsdGeom.GetStageUpAxis(stage) == "Z"
F = "/World/Doosan/flange_link"
P = "/World/Doosan/Hand/robot0_palm"


def pose(path):
    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise ValueError("Missing prim. Check NVIDIA_ASSETS link: " + path)
    return np.array(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    ).T


def rel(path):
    return np.linalg.inv(pose(F)) @ pose(path)


def mm(v):
    return (np.asarray(v) * unit).round(3).tolist()


def mesh_bounds(prefix):
    pts = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if (
            path.startswith(prefix)
            and prim.IsA(UsdGeom.Mesh)
            and ("/Hand/" not in path or "/visuals/" in path)
        ):
            a = rel(path)
            pts.append(
                np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()) @ a[:3, :3].T
                + a[:3, 3]
            )
    if not pts:
        raise ValueError("No geometry for " + prefix)
    v = np.concatenate(pts)
    return dict(low=mm(v.min(0)), high=mm(v.max(0)), size=mm(np.ptp(v, axis=0)))


def primitive(path, frame):
    a = np.linalg.inv(pose(frame)) @ pose(path) if frame else pose(path)
    p = stage.GetPrimAtPath(path)
    assert (p.IsA(UsdGeom.Cube) and UsdGeom.Cube(p).GetSizeAttr().Get() == 1) or (
        p.IsA(UsdGeom.Cylinder)
        and UsdGeom.Cylinder(p).GetHeightAttr().Get() == 1
        and UsdGeom.Cylinder(p).GetRadiusAttr().Get() == 0.5
    )
    return dict(center=mm(a[:3, 3]), local_size=mm(np.linalg.norm(a[:3, :3], axis=0)))


data = dict(
    units="mm",
    note="Saved pose only. XYZ bounds in flange frame. Visual mesh, not collision or swept volume.",
    flange_world=mm(pose(F)[:3, 3]),
    palm_F=mm(rel(P)[:3, 3]),
    RGB_F=mm(rel(F + "/RGBD/Imager")[:3, 3]),
    mesh_F={
        key: mesh_bounds("/World/Doosan/Hand/robot0_" + key)
        for key in ("", "palm", "ff", "mf", "rf", "lf", "th")
    },
    terminal_link_F=mesh_bounds(F + "/"),
    mount_F={
        n: primitive(F + "/" + n, F)
        for n in [
            "Back",
            "Coupler",
            "GripRing",
            "DorsalBracket/Clamp",
            "DorsalBracket/Spar",
            "DorsalBracket/Seat",
            "RGBD/Housing",
        ]
    },
    station_world={
        p.GetName(): primitive(str(p.GetPath()), None)
        for p in stage.GetPrimAtPath("/World/Station").GetChildren()
    },
    bottle_local={
        p.GetName(): primitive(str(p.GetPath()), "/World/Bottle")
        for p in stage.GetPrimAtPath("/World/Bottle").GetChildren()
        if p.IsA(UsdGeom.Cylinder)
    },
)
data["mesh_F"]["hand"] = data["mesh_F"].pop("")
print(json.dumps(data, indent=2))
