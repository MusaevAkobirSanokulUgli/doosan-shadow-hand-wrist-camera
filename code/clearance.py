"""Sample swept finger capsule centrelines against the camera box in flange coordinates."""

from geometry import *


def clearance(q, case):
    tip_to_lens = inv(mount(case)) @ F_P
    links = {"robot0_palm": tip_to_lens}
    distances = []
    for n, v in zip(HAND, q):
        a, b, *_ = joints[n]
        t = links[b] = links[a] @ joint(n, v)
        if not b.endswith(("proximal", "middle", "distal")):
            continue
        k = int(n[-1])
        length, radius = (
            [(26, 9.18), (32, 11), (0, 0), (38, 13)]
            if "_TH" in n
            else [(24, 7.05), (25, 8.05), (45, 10)]
        )[k]
        p = 1000 * xyz(t) + np.linspace(0, length, 51)[:, None] * t[:3, 2]
        box = np.maximum(np.abs(p + [0, 0, 13.75]) - [45.5, 13, 13.75], 0)
        distances.append((float(np.linalg.norm(box, axis=1).min() - radius), b))
    return min(distances)


if __name__ == "__main__":
    for i in range(3):
        run = ROOT / "results" / f"case_{i}"
        samples = json.loads((run / "trace.json").read_text())
        est = min((*clearance(row["joints_rad"][6:], i), row["t"]) for row in samples)
        print(i, est)
        (run / "camera_clearance.json").write_text(
            json.dumps(
                dict(
                    min_estimated_mm=est[0],
                    link=est[1],
                    time_s=est[2],
                    method="10 Hz joint trace, finger capsules vs lens housing box only",
                ),
                indent=2,
            )
        )
