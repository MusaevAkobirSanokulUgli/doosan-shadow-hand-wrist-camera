"""Composition and structure check on an already relinked native layer."""

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
from pxr import Usd, UsdUtils, UsdGeom, UsdPhysics
from geometry import *

try:
    f = str(ROOT / "isaac_sim/scene.usdc")
    stage = Usd.Stage.Open(f)
    layers, assets, missing = UsdUtils.ComputeAllDependencies(f)
    prims = list(stage.Traverse())
    # Measure the lens spacing axis and beam axis in the exported stage, independent of the design file.
    root = "/World/Doosan/flange_link/"

    def pose(name):
        node = stage.GetPrimAtPath(root + name)
        assert node.IsValid(), name
        return np.asarray(
            UsdGeom.Xformable(node).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        ).T

    lenses = pose("RGBD/Lens2")[:3, 3] - pose("RGBD/Lens0")[:3, 3]
    beam = pose("DorsalBracket/Spar")[:3, 1]
    axis_cos = abs(np.dot(lenses, beam)) / (
        np.linalg.norm(lenses) * np.linalg.norm(beam)
    )
    angle = float(np.degrees(np.arccos(np.clip(axis_cos, 0, 1))))
    displacement = float(
        np.linalg.norm(pose("RGBD/Imager")[:3, 3] - pose("RGBD/Lens1")[:3, 3]) * 1000
    )
    assert angle > 89 and displacement < 0.3
    palm = stage.GetPrimAtPath("/World/Doosan/Hand/robot0_palm")
    base = np.asarray(
        UsdGeom.Xformable(palm).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    ).T
    local = np.linalg.inv(base) @ pose("RGBD/Imager")
    dorsal_mm = local[:3, 3] * 1000
    assert abs(dorsal_mm[0]) < 0.1 and dorsal_mm[1] > 90 and abs(local[0, 0]) > 0.999
    data = dict(
        camera_in_palm_mm=dorsal_mm.tolist(),
        bracket_camera_angle_deg=angle,
        optical_origin_to_lens_mm=displacement,
        prims=len(prims),
        layers=len(layers),
        missing=list(missing),
        joints=[p.GetName() for p in prims if p.IsA(UsdPhysics.RevoluteJoint)],
        cameras=[str(p.GetPath()) for p in prims if p.IsA(UsdGeom.Camera)],
        bottle_free=not any(
            "Bottle" in str(r.GetTargets())
            for p in prims
            if p.IsA(UsdPhysics.Joint)
            for r in p.GetRelationships()
        ),
    )
    print(data, flush=True)
    assert (
        not missing
        and set(data["joints"]) == set(ARM + HAND)
        and data["bottle_free"]
        and len(data["cameras"]) == 3
    )
    (ROOT / "results/scene_check.json").write_text(json.dumps(data, indent=2))
finally:
    app.close()
