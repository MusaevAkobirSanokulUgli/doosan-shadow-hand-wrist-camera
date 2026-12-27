"""Fixed master inspection. Inputs are rectified RGB and registered optical Z in metres."""

from pathlib import Path
import cv2
import numpy as np
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parents[1]
MODEL = np.load(ROOT / "models/bottle_rgb.npz")
REF_MM = np.array(
    [780.0, 30.0]
)  # robot base XY of taught nominal bottle, not the wrist origin


def map_uv(H, uv):
    uv = np.asarray(uv, float).reshape(-1, 2)
    a = np.column_stack((uv, np.ones(len(uv)))) @ H.T
    return a[:, :2] / a[:, 2:]


def datums(rgb):
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    mask = (r - g > 60) & (b - g > 35) & (r > 135)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    pts = centers[(stats[:, 4] > 100) & (stats[:, 4] < 600)]
    if len(pts) != 4:
        raise ValueError("Four station marks required")
    rows = np.split(pts[pts[:, 1].argsort()], 2)
    return np.vstack([r[r[:, 0].argsort()] for r in rows])


@dataclass
class Calibration:
    H: np.ndarray
    inverse_depth: np.ndarray
    marks: np.ndarray
    hull: np.ndarray
    size: tuple
    audit: dict

    def check(self, rgb):
        if tuple(rgb.shape) != tuple(self.size):
            raise ValueError("Camera profile changed")
        delta = np.linalg.norm(datums(rgb) - self.marks, axis=1).max()
        if delta > 2:
            raise ValueError("Camera moved or marks disturbed")
        return float(delta)

    def save(self, path):
        np.savez(
            path,
            H=self.H,
            inverse_depth=self.inverse_depth,
            marks=self.marks,
            hull=self.hull,
            size=self.size,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            return cls(**dict(a), audit={})


def calibrate(rgb, d, center_mm=REF_MM):
    board = cv2.aruco.CharucoBoard(
        (9, 7), 0.025, 0.018, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    )
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    )
    if ids is None or len(ids) < 36:
        raise ValueError("Board incomplete")
    uv = corners[:, 0]
    ids = ids.ravel()
    xy = (board.getChessboardCorners()[ids, :2] * 1000 - [112.5, 87.5]) * [
        1,
        -1,
    ] + center_mm
    val = ids % 4 == 1
    H, good = cv2.findHomography(uv[~val], xy[~val], cv2.RANSAC, 1.0)
    if H is None or good.sum() < 28 or val.sum() < 8:
        raise ValueError("Weak coverage")
    errs = np.linalg.norm(map_uv(H, uv[val]) - xy[val], axis=1)
    hull = cv2.convexHull(xy[~val][good.ravel() > 0].astype("float32"))
    if cv2.contourArea(hull) < 19000 or not np.isfinite(errs).all() or errs.max() > 1.2:
        raise ValueError("Board validation failed")
    z = cv2.remap(d, uv[:, 0:1], uv[:, 1:2], cv2.INTER_LINEAR).ravel()
    ok = np.isfinite(z) & (z > 0.18) & (z < 1.2) & (~val)
    if ok.sum() < 25:
        raise ValueError("Invalid board depth")
    # Plane depth obeys 1/Z = a*u+b*v+c for a pinhole RGB-D pair.
    A = np.column_stack([uv, np.ones(len(z))])
    coef = np.linalg.lstsq(A[ok], 1 / z[ok], rcond=None)[0]
    if np.max(np.abs(1 / (A[ok] @ coef) - z[ok])) > 0.003:
        raise ValueError("Depth plane residual")
    return Calibration(
        H,
        coef,
        datums(rgb),
        hull,
        rgb.shape,
        dict(
            fit=int(good.sum()),
            held_out=int(val.sum()),
            max_mm=float(errs.max()),
            rms_mm=float(np.sqrt(np.mean(errs**2))),
        ),
    )


def locate(cal, rgb, d, *, fast=False):
    drift = cal.check(rgb)
    if d.shape != rgb.shape[:2]:
        raise ValueError("RGB-D registration required")
    w, b, v, c = [MODEL[k] for k in ("w", "b", "v", "c")]
    # The RGB MLP identifies the orange shoulder. Localize the blue cap at the surveyed plane.
    if fast:
        # Optional laptop optimization for this one orange SKU only.
        red = (rgb[:, :, 0] > rgb[:, :, 1]) & (rgb[:, :, 0] > rgb[:, :, 2])
        flat = rgb[red].astype(np.float32) / 127.5 - 1
        orange = np.zeros(d.shape, np.uint8)
        orange[red] = (np.tanh(flat @ w + b) @ v + c).ravel() > np.log(3)
    else:
        flat = rgb.reshape(-1, 3).astype(np.float32) / 127.5 - 1
        orange = ((np.tanh(flat @ w + b) @ v + c).reshape(d.shape) > np.log(3)).astype(
            "uint8"
        )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(orange)
    candidates = np.where(stats[1:, 4] > 1100)[0] + 1
    if len(candidates) > 1:
        raise ValueError("Multiple orange objects")
    if len(candidates) == 0:
        return None
    i = candidates[0]
    x, y, w, h, _ = stats[i]
    if min(x, y, d.shape[1] - x - w, d.shape[0] - y - h) < 3:
        return None
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    cap = ((b - r > 45) & (b - g > 14) & (r < 150)).astype("uint8")
    patch = cap[y : y + h, x : x + w]
    contours, _ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    big = [p for p in contours if cv2.contourArea(p) > 900]
    if len(big) != 1:
        return None
    p = big[0] + np.array([x, y], np.int32)
    (u, v), axes, _ = cv2.fitEllipse(p)
    xy = map_uv(cal.H, [[u, v]])[0]
    if cv2.pointPolygonTest(cal.hull, tuple(xy), True) < 1:
        return None
    diam = 2 * np.median(np.linalg.norm(map_uv(cal.H, p[:, 0]) - xy, axis=1))
    if abs(diam - 37) > 4.5 or min(axes) / max(axes) < 0.87:
        return None
    Y, X = np.ogrid[: d.shape[0], : d.shape[1]]
    core = (X - u) ** 2 + (Y - v) ** 2 < (0.3 * min(axes)) ** 2
    dep = d[core]
    dep = dep[np.isfinite(dep) & (dep > 0)]
    if len(dep) < 0.85 * core.sum():
        raise ValueError("Missing depth")
    plane_error = 1000 * (
        np.median(dep) - 1 / (np.array([u, v, 1]) @ cal.inverse_depth)
    )
    if abs(plane_error) > 5:
        raise ValueError("Invalid cap height")
    return dict(
        xy_mm=xy.tolist(),
        uv=[u, v],
        diameter_mm=float(diam),
        depth_error_mm=float(plane_error),
        drift_px=drift,
    )
