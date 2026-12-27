from cell import *
from pxr import Sdf
import cv2
import omni.replicator.core as rep
from isaacsim.sensors.camera import Camera


def board(stage):
    b = cv2.aruco.CharucoBoard(
        (9, 7), 0.025, 0.018, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    )
    path = ROOT / "isaac_sim/charuco.png"
    cv2.imwrite(str(path), b.generateImage((900, 700)))
    mesh = UsdGeom.Mesh.Define(stage, "/World/CalibrationBoard")
    mesh.CreatePointsAttr(
        [
            tuple(BOARD + [y, z, 0])
            for y, z in [
                (-0.1125, -0.0875),
                (0.1125, -0.0875),
                (0.1125, 0.0875),
                (-0.1125, 0.0875),
            ]
        ]
    )
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    ).Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    mat = UsdShade.Material.Define(stage, "/World/BoardMat")
    shader = UsdShade.Shader.Define(stage, "/World/BoardMat/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    tex = UsdShade.Shader.Define(stage, "/World/BoardMat/Texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(path))
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    uv = UsdShade.Shader.Define(stage, "/World/BoardMat/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        uv.ConnectableAPI(), "result"
    )
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb"
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return b, mesh


def look(p, at):
    z = np.array(at) - p
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


class Optics:
    def __init__(self, cell, case=0):
        self.cell = cell
        s = cell.stage
        self.b, self.mesh = board(s)
        shape(
            s,
            "/World/Panel",
            BOARD - [0, 0, 0.006],
            [0.246, 0.196, 0.011],
            (0.97, 0.97, 0.97),
        )
        shape(
            s,
            "/World/Column",
            [0.78, 0.03, 0.109],
            [0.055, 0.055, 0.220],
            (0.18, 0.23, 0.29),
        )
        self.path = "/World/Doosan/flange_link"
        self.body = UsdGeom.Xform.Define(s, self.path + "/RGBD")
        self.tr = self.body.AddTranslateOp()
        self.rotation = self.body.AddOrientOp()
        from wrist import bracket

        bracket(s, shape, case)
        a = mount(case)
        self.tr.Set(Gf.Vec3d(*xyz(a)))
        self.rotation.Set(orient(a[:3, :3]))
        self.cam = Camera(
            self.path + "/RGBD/Imager", resolution=(800, 600), frequency=30
        )
        self.cam.set_local_pose(
            np.zeros(3), np.array([1.0, 0, 0, 0]), camera_axes="ros"
        )
        self.cam.set_clipping_range(0.018, 10.0)
        self.view = Camera("/World/Studio", resolution=(960, 720), frequency=30)
        self.view.set_clipping_range(0.01, 20.0)
        self.detail = Camera("/World/ThumbView", resolution=(640, 480), frequency=30)
        self.detail.set_clipping_range(0.01, 20.0)
        pos = np.array([1.16, -0.135, 0.215])
        self.detail.set_world_pose(
            pos, quat(look(pos, [0.78, 0.04, 0.125])), camera_axes="ros"
        )
        self.overview()

    def mount_view(self, side):
        eye = np.array([[1.06, 0.031, 0.39], [0.715, -0.39, 0.48]][side])
        self.view.set_world_pose(
            eye, quat(look(eye, [0.691, 0.031, 0.625])), camera_axes="ros"
        )

    def overview(self, close=False):
        eye = (
            np.array([1.034, 0.455, 0.232]) if close else np.array([1.84, -1.79, 1.30])
        )
        target = [0.79, 0.034, 0.147] if close else [0.58, 0, 0.35]
        self.view.set_world_pose(eye, quat(look(eye, target)), camera_axes="ros")

    def start(self):
        for cam, f in [(self.cam, 2.15), (self.view, 2.15), (self.detail, 2.15)]:
            cam.initialize()
            cam.set_focal_length(f)
            cam.set_horizontal_aperture(2.0955)
        self.depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        self.depth.attach([self.cam.get_render_product_path()])
        self.K = self.cam.get_intrinsics_matrix().astype(float)
        self.render(8)

    def render(self, n=11):
        for _ in range(n):
            self.cell.w.render()

    def shot(self):
        self.render()
        return np.ascontiguousarray(self.cam.get_rgba()[:, :, :3]), np.array(
            self.depth.get_data()
        ).copy()

    def main(self):
        return np.ascontiguousarray(self.view.get_rgba()[:, :, :3])

    def close(self):
        self.depth.detach()
        self.cam.pause()
        self.view.pause()
        self.detail.pause()
