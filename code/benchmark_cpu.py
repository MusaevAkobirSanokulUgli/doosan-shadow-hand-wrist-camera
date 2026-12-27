"""Time only detection and calibration guard, excluding capture, transfer and IO."""

import time, json, platform, sys

fast = "--full" not in sys.argv
from vision import cv2, np, ROOT, locate, calibrate
from laptop import frame

folder = ROOT / "results/case_1"
cal = calibrate(*frame(folder / "board.npz"))
pairs = [frame(folder / f"fresh{i}.npz") for i in range(1, 6)]
cv2.setNumThreads(1)
timings = []
for i in range(55):
    start = time.perf_counter()
    hit = locate(cal, *pairs[i % 5], fast=fast)
    if hit is None:
        raise ValueError("Missed frame")
    if i >= 5:
        timings.append(1000 * (time.perf_counter() - start))
print(
    json.dumps(
        dict(
            python=platform.python_version(),
            opencv=cv2.__version__,
            samples=len(timings),
            median_ms=float(np.median(timings)),
            p95_ms=float(np.percentile(timings, 95)),
            host=platform.machine(),
            resolution=[800, 600],
            scope=("CPU fast path" if fast else "CPU full path")
            + ", warm arrays in RAM, one OpenCV and BLAS thread, excludes camera and network",
        ),
        indent=2,
    )
)
