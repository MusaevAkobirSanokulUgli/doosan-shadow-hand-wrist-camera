"""Counterfactual only. A rejected stale transform is never sent to a robot."""

from laptop import frame
from vision import ROOT, calibrate, locate, map_uv, np
import json


def audit():
    out = []
    nominal = calibrate(*frame(ROOT / "results/case_0/board.npz"))
    for i in range(3):
        folder = ROOT / "results" / f"case_{i}"
        rgb, d = frame(folder / "fresh1.npz")
        fresh = calibrate(*frame(folder / "board.npz"))
        hit = locate(fresh, rgb, d)
        truth = np.array(
            json.loads((folder / "metrics.json").read_text())["preclose_mm"][:2]
        )
        try:
            nominal.check(rgb)
            guard = "ACCEPT"
        except ValueError:
            guard = "BLOCK"
        stale = map_uv(nominal.H, [hit["uv"]])[0]
        out.append(
            dict(
                case=i,
                nominal_map_check=guard,
                stale_if_bypassed_mm=float(np.linalg.norm(stale - truth)),
                recalibrated_first_frame_mm=float(np.linalg.norm(hit["xy_mm"] - truth)),
            )
        )
    return out


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
