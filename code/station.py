"""Doosan MJCF (metres, wxyz) to USD. The belt moves contacts via PhysX."""

from geometry import *
from pxr import UsdGeom, UsdPhysics, Gf, PhysxSchema, Vt


def qf(R):
    return Gf.Quatf(*np.roll(Rot.from_matrix(R).as_quat(), 1).tolist())


def arm(stage):
    base = "/World/Doosan"
    UsdPhysics.ArticulationRootAPI.Apply(UsdGeom.Xform.Define(stage, base).GetPrim())
    t = np.eye(4)
    for i, link in enumerate([XML, *XML.iter("body")]):
        path = base + ("/flange_link" if i == 6 else f"/link_{i}")
        if i:
            offset = frames[ARM[i - 1]][0]
            t = t @ offset
        body = UsdGeom.Xform.Define(stage, path)
        body.AddTranslateOp().Set(Gf.Vec3d(*xyz(t).tolist()))
        body.AddOrientOp().Set(qf(t[:3, :3]))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
        if i:
            inertia = link.find("inertial")
            mass.CreateMassAttr(float(inertia.get("mass")))
            mass.CreateCenterOfMassAttr(Gf.Vec3f(*vec(inertia, "pos").tolist()))
            mass.CreateDiagonalInertiaAttr(
                Gf.Vec3f(*vec(inertia, "diaginertia").tolist())
            )
            mass.CreatePrincipalAxesAttr(qf(matrix(inertia)))
            j = UsdPhysics.RevoluteJoint.Define(stage, base + "/" + ARM[i - 1])
            j.CreateBody0Rel().SetTargets([prev])
            j.CreateAxisAttr("Z")
            j.CreateLocalPos0Attr(Gf.Vec3f(*xyz(offset).tolist()))
            j.CreateLocalRot0Attr(qf(offset[:3, :3]))
            j.CreateLowerLimitAttr(float(joints[ARM[i - 1]][-1][0]))
            j.CreateUpperLimitAttr(float(joints[ARM[i - 1]][-1][1]))
            UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
        else:
            mass.CreateMassAttr(2.0)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.01))
            j = UsdPhysics.FixedJoint.Define(stage, base + "/anchor")
        j.CreateBody1Rel().SetTargets([path])
        prev = path
        for g in link.findall("geom"):
            name = g.get("mesh")
            f = ROOT / "isaac_sim/m1013/assets" / (name + ".stl")
            tri = np.fromfile(
                f,
                dtype=[("normal", "<f4", 3), ("xyz", "<f4", (3, 3)), ("attr", "<u2")],
                offset=84,
            )
            points, idx = np.unique(
                tri["xyz"].reshape(-1, 3), axis=0, return_inverse=True
            )
            mesh = UsdGeom.Mesh.Define(stage, path + "/" + name)
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points * 0.001))
            mesh.CreateFaceVertexIndicesAttr(
                Vt.IntArray.FromNumpy(idx.flatten().astype(np.int32))
            )
            mesh.CreateFaceVertexCountsAttr(
                Vt.IntArray.FromNumpy(np.full(len(tri), 3, np.int32))
            )
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateDisplayColorAttr(
                [
                    Gf.Vec3f(
                        *(
                            (0.77, 0.82, 0.87)
                            if g.get("material") == "white"
                            else (0.06, 0.13, 0.21)
                        )
                    )
                ]
            )
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(
                "convexHull"
            )
            PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim()).CreateContactOffsetAttr(
                0.001
            )


def factory(s, shape, bind, m):
    dark = (0.05, 0.095, 0.145)
    grey = (0.28, 0.36, 0.45)
    cyan = (0.035, 0.53, 0.48)

    def box(name, pos, dims, col, solid=False):
        b = shape(s, "/World/Station/" + name, pos, dims, col)
        if solid:
            UsdPhysics.CollisionAPI.Apply(b)
        return b

    b = box(
        "Belt", [0.96, 0.03, -0.018], [1.06, 0.31, 0.034], (0.074, 0.16, 0.20), True
    )
    UsdPhysics.RigidBodyAPI.Apply(b).CreateKinematicEnabledAttr(True)
    bind(b, m)
    motor = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(b).GetSurfaceVelocityAttr()
    motor.Set(Gf.Vec3f(0.0))
    for k, y in enumerate([-0.137, 0.197]):
        box(f"Rail{k}", [0.96, y, -0.073], [1.12, 0.024, 0.12], grey)
        box(f"Band{k}", [0.96, y, -0.052], [1.12, 0.025, 0.009], cyan)
        for j, x in enumerate([0.49, 1.43]):
            box(f"Leg{k}{j}", [x, y, -0.465], [0.055, 0.051, 0.664], dark)
            box(f"Foot{k}{j}", [x, y, -0.798], [0.10, 0.09, 0.012], grey)
    for k, x in enumerate([0.43, 1.49]):
        shape(
            s,
            f"/World/Station/Roller{k}",
            [x, 0.03, -0.06],
            [0.116, 0.116, 0.31],
            grey,
            "Cylinder",
            rot("x", np.pi / 2),
        )
    box("Pedestal", [0, 0, -0.410], [0.235, 0.235, 0.776], dark, True)
    box("Base", [0, 0, -0.011], [0.31, 0.31, 0.022], grey, True)
    box(
        "PlaceBench",
        [0.78, -0.32, -0.031],
        [0.48, 0.32, 0.060],
        (0.32, 0.39, 0.43),
        True,
    )
    for k, x in enumerate([0.59, 0.97]):
        for j, y in enumerate([-0.20, -0.44]):
            box(f"Stand{k}{j}", [x, y, -0.43], [0.045, 0.045, 0.738], dark)
    for i in [-1, 1]:
        box(
            "TargetX" + str(i + 1),
            [0.78 + i * 0.06, -0.275, -0.0008],
            [0.004, 0.124, 0.0004],
            cyan,
        )
        box(
            "TargetY" + str(i + 1),
            [0.78, -0.275 + i * 0.06, -0.0008],
            [0.124, 0.004, 0.0004],
            cyan,
        )
    box("Floor", [0, 0, -0.811], [12, 12, 0.024], (0.13, 0.17, 0.21), True)
    for i, x in enumerate([0.705, 0.855]):
        for j, y in enumerate([-0.137, 0.197]):
            shape(
                s,
                f"/World/Station/Datum{i}{j}",
                [x, y, -0.012],
                [0.018, 0.018, 0.002],
                (0.85, 0.008, 0.48),
                "Cylinder",
            )
    return motor
