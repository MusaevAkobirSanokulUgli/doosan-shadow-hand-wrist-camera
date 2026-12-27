"""Read ArUco IDs and corners from a camera photo. No robot, training or depth required."""

import argparse
from pathlib import Path
import cv2 as cv
import numpy as np


def read(image):
    if image is None:
        raise ValueError("Image could not be read")
    # The dictionary must match the one used to print the tag.
    dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_100)
    detector = cv.aruco.ArucoDetector(dictionary)
    corners, ids, _ = detector.detectMarkers(cv.cvtColor(image, cv.COLOR_BGR2GRAY))
    if ids is None:
        return [], image.copy()
    result = []
    for id_, points in zip(ids.ravel(), corners):
        q = points[0]
        # A square's diagonals intersect at its physical centre, even in perspective.
        h = np.column_stack((q, np.ones(4)))
        center = np.cross(np.cross(h[0], h[2]), np.cross(h[1], h[3]))
        if abs(center[2]) < 1e-8:
            continue
        u, v = center[:2] / center[2]
        result.append((int(id_), round(float(u), 1), round(float(v), 1)))
    return result, cv.aruco.drawDetectedMarkers(image.copy(), corners, ids)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("photo", type=Path)
    p.add_argument("--out", type=Path, default=Path("detected.png"))
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output file with --out")
    values, preview = read(cv.imread(str(args.photo)))
    if not values:
        p.error("No ID. Check the dictionary, white margin, lighting and focus.")
    for tag, u, v in values:
        print(f"ID {tag}   u = {u} px   v = {v} px")
    if not cv.imwrite(str(args.out), preview):
        p.error("Cannot save preview")
