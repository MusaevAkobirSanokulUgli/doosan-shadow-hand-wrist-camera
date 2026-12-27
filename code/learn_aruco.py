"""Offline ArUco and ChArUco lesson using the saved wrist-camera frames."""

import argparse
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from vision import ROOT, calibrate, locate, REF_MM, map_uv


def explain(case, out):
    folder = ROOT / "results" / f"case_{case}"
    out.mkdir(exist_ok=True, parents=True)
    dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_100)
    board = cv.aruco.CharucoBoard((9, 7), 0.025, 0.018, dictionary)
    marker = cv.aruco.generateImageMarker(dictionary, 11, 240)
    tile = cv.copyMakeBorder(marker, 40, 40, 40, 40, cv.BORDER_CONSTANT, value=255)
    det = cv.aruco.ArucoDetector(dictionary)
    rotations = []
    for i in range(4):
        _, ids, _ = det.detectMarkers(np.ascontiguousarray(np.rot90(tile, i)))
        if ids is None or ids.tolist() != [[11]]:
            raise ValueError("ID 11 not decoded")
        rotations.append(int(ids[0, 0]))

    def read(name):
        with np.load(folder / (name + ".npz"), allow_pickle=False) as data:
            return data["rgb"], data["d"]

    rgb, depth = read("board")
    cal = calibrate(rgb, depth)
    corners, ids, polys, tags = cv.aruco.CharucoDetector(board).detectBoard(
        cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    )
    points = corners[:, 0, :]
    grid = board.getChessboardCorners()[ids.ravel(), :2] * 1000
    xy = (grid - [112.5, 87.5]) * [1, -1] + REF_MM
    held = ids.ravel() % 4 == 1
    _, mask = cv.findHomography(points[~held], xy[~held], cv.RANSAC, 1.0)
    used = ~held
    used[used] = mask.ravel().astype(bool)
    assert int(used.sum()) == cal.audit["fit"]
    bgr = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
    mark_view = bgr.copy()
    for poly, num in zip(polys, tags.ravel()):
        cv.polylines(
            mark_view,
            [poly[0].astype(np.int32)],
            True,
            (0, 208, 255) if num == 11 else (198, 207, 0),
            2,
            cv.LINE_AA,
        )
    corner_view = bgr.copy()
    for pt, fit, val in zip(points, used, held):
        center = tuple(np.rint(pt).astype(int))
        if fit:
            cv.circle(corner_view, center, 7, (22, 38, 54), -1, cv.LINE_AA)
            cv.circle(corner_view, center, 5, (141, 236, 22), -1, cv.LINE_AA)
        elif val:
            cv.drawMarker(
                corner_view, center, (0, 0, 0), cv.MARKER_DIAMOND, 17, 6, cv.LINE_AA
            )
            cv.drawMarker(
                corner_view, center, (0, 190, 255), cv.MARKER_DIAMOND, 17, 3, cv.LINE_AA
            )
    fresh = [read("fresh" + str(i)) for i in range(1, 6)]
    hits = [locate(cal, *pair) for pair in fresh]
    if any(h is None for h in hits):
        raise ValueError("Missing bottle")
    cap = cv.cvtColor(fresh[0][0], cv.COLOR_RGB2BGR)
    cv.drawMarker(
        cap,
        tuple(np.rint(hits[0]["uv"]).astype(int)),
        (0, 255, 255),
        cv.MARKER_CROSS,
        30,
        3,
        cv.LINE_AA,
    )
    offsets = np.round(np.median([h["xy_mm"] for h in hits], axis=0) - REF_MM, 1)
    for name, im in [
        ("id11", tile),
        ("aruco", mark_view),
        ("corners", corner_view),
        ("cap", cap),
    ]:
        if not cv.imwrite(str(out / (name + ".png")), im):
            raise IOError(name)
    data = dict(
        case=case,
        rotations_0_90_180_270=rotations,
        detected_ids=sorted(tags.ravel().tolist()),
        absent_ids=sorted(
            set(board.getIds().ravel().tolist()) - set(tags.ravel().tolist())
        ),
        corners_found=len(ids),
        **cal.audit,
        first_frame_uv=hits[0]["uv"],
        median_delta_mm=offsets.tolist(),
        points=[
            dict(
                id=int(idx),
                uv=pt.round(2).astype(float).tolist(),
                base_mm=pos.tolist(),
                role="fit" if fit else "check" if val else "excluded",
            )
            for idx, pt, pos, fit, val in zip(ids.ravel(), points, xy, used, held)
        ],
    )
    (out / "detection.json").write_text(json.dumps(data, indent=2))
    print({k: v for k, v in data.items() if k != "points"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case", type=int, choices=[0, 1, 2], default=1)
    p.add_argument("--out", type=Path, default=Path("aruco_demo"))
    args = p.parse_args()
    explain(args.case, args.out)
