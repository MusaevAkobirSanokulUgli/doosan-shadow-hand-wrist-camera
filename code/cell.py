"""Compose the Doosan arm and NVIDIA Shadow Hand palm as a single 28-axis mechanism."""

from geometry import *
import os
from pxr import UsdGeom, UsdPhysics, Gf, PhysxSchema, UsdShade
from isaacsim.core.api import World
from isaacsim.core.prims import Articulation, XFormPrim, RigidPrim
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from station import arm, factory
import omni.usd
from pxr import UsdLux

ASSET = os.environ.get("ISAAC_ASSETS", "/opt/isaacsim_assets/Assets/Isaac/4.5")
DT = 1 / 240
HOME = ik(MASTER, [0, 0.12, 1.32, 3.14, -1.7, 0])
# J3..J0 for FF, MF and RF, J4..J0 for LF and TH.
OPEN = np.array(
    [0, 0.04, 0.05, 0.03] * 3
    + [0.02, 0, 0.04, 0.05, 0.03]
    + [-0.44, 1.19, 0, 0.31, -0.05]
)
CLOSE = np.array(
    [0, 0.91, 1.18, 0.83] * 3
    + [0.08, 0, 0.99, 1.16, 0.85]
    + [0.33, 1.22, 0.03, 0.28, -1.35]
)


def quat(R):
    return np.roll(Rot.from_matrix(R).as_quat(), 1)


def orient(R):
    return Gf.Quatf(*map(float, quat(R)))


def read(prim):
    pos, q = prim.get_world_poses()
    return T(pos[0], Rot.from_quat(np.roll(q[0], -1)).as_matrix())


def shape(stage, path, p, size, color, kind="Cube", R=None):
    s = getattr(UsdGeom, kind).Define(stage, path)
    if kind == "Cube":
        s.CreateSizeAttr(1.0)
    else:
        s.CreateRadiusAttr(0.5)
        s.CreateHeightAttr(1.0)
    s.AddTranslateOp().Set(Gf.Vec3d(*map(float, p)))
    if R is not None:
        s.AddOrientOp().Set(orient(R))
    s.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    s.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return s.GetPrim()


def friction(stage):
    m = UsdShade.Material.Define(stage, "/World/GripMaterial")
    a = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    a.CreateStaticFrictionAttr(1.25)
    a.CreateDynamicFrictionAttr(0.95)
    a.CreateRestitutionAttr(0.0)
    return m


def bind(p, m):
    UsdShade.MaterialBindingAPI.Apply(p).Bind(
        m, UsdShade.Tokens.strongerThanDescendants, "physics"
    )


def bottle(stage, p, m):
    path = "/World/Bottle"
    root = UsdGeom.Xform.Define(stage, path)
    root.AddTranslateOp().Set(Gf.Vec3d(*map(float, p)))
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(0.115)
    for name, z, d, h, col in [
        ("Body", 0, 0.066, 0.19, (0.93, 0.105, 0.015)),
        ("Shoulder", 0.1, 0.055, 0.011, (0.93, 0.105, 0.015)),
        ("Neck", 0.113, 0.033, 0.017, (0.93, 0.105, 0.015)),
        ("Cap", 0.128, 0.037, 0.014, (0.035, 0.10, 0.21)),
    ]:
        prim = shape(stage, path + "/" + name, [0, 0, z], [d, d, h], col, "Cylinder")
        UsdPhysics.CollisionAPI.Apply(prim)
        bind(prim, m)
        PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(0.001)
    return path


class Cell:
    def __init__(self, initial, xy=(1.20, 0.045), mass=0.115):
        self.w = World(
            stage_units_in_meters=1.0,
            physics_dt=DT,
            rendering_dt=1 / 30,
            backend="numpy",
        )
        self.stage = s = omni.usd.get_context().get_stage()
        UsdLux.DomeLight.Define(s, "/World/Sky").CreateIntensityAttr(1350)
        arm(s)
        hand = add_reference_to_stage(
            ASSET + "/Isaac/Robots/ShadowHand/shadow_hand.usd", "/World/Doosan/Hand"
        )
        hand.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        hand.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
        # Replace the standalone forearm and its two wrist axes with the Doosan flange.
        for name in (
            "robot0_hand_mount",
            "robot0_forearm",
            "robot0_wrist",
            "joints/rootJoint",
            "joints/robot0_forearm",
            "joints/robot0_WRJ1",
            "joints/robot0_WRJ0",
        ):
            s.GetPrimAtPath("/World/Doosan/Hand/" + name).SetActive(False)
        j = UsdPhysics.FixedJoint.Define(s, "/World/Doosan/AdapterJoint")
        j.CreateBody0Rel().SetTargets(["/World/Doosan/flange_link"])
        j.CreateBody1Rel().SetTargets(["/World/Doosan/Hand/robot0_palm"])
        j.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0.026))
        j.CreateLocalRot0Attr(orient(F_P[:3, :3]))
        from wrist import finish_hand

        finish_hand(s, shape)
        m = friction(s)
        for b in s.Traverse():
            if b.GetName() in HAND + ARM:
                drive = UsdPhysics.DriveAPI.Apply(b, "angular")
                finger = b.GetName() in HAND
                for attr, val in [
                    (
                        "Stiffness",
                        (0.07 if "_TH" in b.GetName() else 0.025) if finger else 4500.0,
                    ),
                    ("Damping", 0.003 if finger else 120.0),
                    (
                        "MaxForce",
                        (0.55 if "_TH" in b.GetName() else 0.16) if finger else 1700.0,
                    ),
                ]:
                    getattr(drive, "Create" + attr + "Attr")(val)
            if "/Hand/" in str(b.GetPath()) and b.HasAPI(UsdPhysics.CollisionAPI):
                bind(b, m)
                PhysxSchema.PhysxCollisionAPI.Apply(b).CreateContactOffsetAttr(0.001)
        phys = PhysxSchema.PhysxArticulationAPI.Apply(s.GetPrimAtPath("/World/Doosan"))
        phys.CreateSolverPositionIterationCountAttr(32)
        phys.CreateSolverVelocityIterationCountAttr(8)
        phys.CreateEnabledSelfCollisionsAttr(False)
        self.motor = factory(s, shape, bind, m)
        path = bottle(s, [*xy, 0.096], m)
        UsdPhysics.MassAPI(s.GetPrimAtPath(path)).GetMassAttr().Set(mass)
        from contacts import FingerContacts

        self.contact = FingerContacts(s.GetPrimAtPath(path))
        self.xy = xy
        self.initial = initial
        self.robot = self.w.scene.add(Articulation("/World/Doosan", name="m1013"))
        self.b = self.w.scene.add(RigidPrim(path, name="payload"))
        self.f = XFormPrim("/World/Doosan/flange_link", name="flange")
        self.p = XFormPrim("/World/Doosan/Hand/robot0_palm", name="palm")
        self.hook = None

    def start(self):
        self.w.reset()
        names = self.robot.dof_names
        print("DOF", names, flush=True)
        assert len(names) == 28
        self.ids = np.array([names.index(n) for n in ARM + HAND])
        self.q = np.r_[self.initial, OPEN]
        self.robot.set_joint_positions(self.q[None, :], joint_indices=self.ids)
        self.hold(100)
        print(
            "FK check",
            err(read(self.f), fk(self.initial)),
            err(read(self.p), read(self.f) @ F_P),
            flush=True,
        )

    def hold(self, n):
        self.move(self.q[:6], self.q[6:], n)

    def move(self, arm, hand, n):
        old = self.q.copy()
        goal = np.r_[arm, hand]
        for i in range(n):
            u = (i + 1) / n
            u = u * u * (3 - 2 * u)
            self.q = old + (goal - old) * u
            self.robot.set_joint_position_targets(
                self.q[None, :], joint_indices=self.ids
            )
            self.contact.current.clear()
            self.w.step(render=False)
            self.contact.sample()
            if self.hook:
                self.hook(self)

    def line(self, target, n, hand=None):
        origin = fk(self.q[:6])
        hand = self.q[6:] if hand is None else hand
        steps = max(1, n // 24)
        for i in range(steps):
            u = (i + 1) / steps
            t = T(xyz(origin) * (1 - u) + xyz(target) * u, target[:3, :3])
            self.move(ik(t, self.q[:6]), hand, n // steps)

    def log(self, label):
        print("CONTACT", label, self.contact.summary(96), flush=True)
        print(
            "STEP",
            label,
            "b",
            xyz(read(self.b)).round(5),
            "p",
            xyz(read(self.p)).round(4),
            "palm local",
            xyz(inv(read(self.p)) @ read(self.b)).round(4),
            "q",
            self.robot.get_joint_positions()[0, self.ids].round(2),
            flush=True,
        )
