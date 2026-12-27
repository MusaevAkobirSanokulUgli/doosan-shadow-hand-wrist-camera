"""Render back, palm, profile and oblique inspections of the same dorsal fixture."""

from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "anti_aliasing": 0,
        "extra_args": ["--/app/asyncRendering=false"],
    }
)
from optics import *

try:
    w = Cell(HOME, (0.814, 0.045))
    o = Optics(w, 1)
    w.start()
    o.start()
    for key in ["CalibrationBoard", "Column", "Panel"]:
        UsdGeom.Imageable(w.stage.GetPrimAtPath("/World/" + key)).MakeInvisible()
    for label, eye in zip(
        ["back", "palm", "side", "oblique"],
        [
            [1.06, 0.031, 0.39],
            [0.25, 0.03, 0.385],
            [0.715, -0.39, 0.48],
            [1.016, -0.24, 0.41],
        ],
    ):
        pos = np.array(eye)
        o.view.set_world_pose(
            pos, quat(look(pos, [0.691, 0.031, 0.625])), camera_axes="ros"
        )
        o.render(12)
        dst = ROOT / "documentation/images" / f"Wrist_{label}.jpg"
        if not cv2.imwrite(str(dst), o.main()[:, :, ::-1]):
            raise OSError(dst)
    o.close()
finally:
    app.close()
