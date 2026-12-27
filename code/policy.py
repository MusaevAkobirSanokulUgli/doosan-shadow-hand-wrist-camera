"""Two-stage five-finger control. The four-finger PPO checkpoint is incompatible."""

from cell import *

PARTIAL = OPEN + 0.63 * (CLOSE - OPEN)
RELAX = np.array(
    [0, 0.57, 0.73, 0.56] * 3
    + [0.02, 0, 0.48, 0.65, 0.56]
    + [-0.04, 1.22, 0.03, 0.28, -1.16]
)
RELEASE_TRIM_MM = np.array([4.2, -4.9])
