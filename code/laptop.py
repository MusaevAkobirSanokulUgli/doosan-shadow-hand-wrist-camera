"""Offline laptop entry point. No devices opened. Rectified RGB+depth archives -> robot offsets."""

import argparse, json
from vision import ROOT, np, calibrate, locate, Calibration
from controller import VirtualRegisters, Laptop, Robot, Belt, require
from hand_replay import check


def frame(path):
    with np.load(path, allow_pickle=False) as f:
        return f["rgb"], f["d"]


def replay(folder):
    metrics = json.loads((folder / "metrics.json").read_text())
    cal = calibrate(*frame(folder / "board.npz"))
    plc = Belt()
    pc = Laptop(plc)
    robot = Robot()
    trigger = locate(cal, *frame(folder / "trigger.npz"))
    require(trigger is not None, "Trigger missing")
    pc.process(0.0, trigger, False)
    plc.sample(0.1, True, 120.0)
    plc.sample(0.7, True, 0.0)
    for i in range(1, 6):
        t = 1.0 + i / 10
        hit = locate(cal, *frame(folder / f"fresh{i}.npz"))
        packet = pc.process(t, hit, plc.sample(t, True, 0.0))
    bus = VirtualRegisters()
    bus.publish(packet)
    words = bus.read()
    require(words == metrics["words"], "Replay differs from recorded offsets")
    target = robot.receive(words, plc, True, True, 0.01)
    bus.complete(robot.ack)
    return dict(
        register_log=bus.writes,
        case=metrics["case"],
        mode="offline",
        calibration=cal.audit,
        stop_count=plc.writes,
        trigger_mm=trigger["xy_mm"],
        dx_mm=packet.dx / 10,
        dy_mm=packet.dy / 10,
        words=words,
        robot_local_xyz_mm=(target * 1000).tolist(),
        mock_serial_frames=len(check()["serial"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--case", type=int, choices=[0, 1, 2], default=1)
    b = sub.add_parser("calibrate")
    b.add_argument("board")
    b.add_argument("output")
    b.add_argument("--center", nargs=2, type=float, required=True)
    m = sub.add_parser("inspect")
    m.add_argument("calibration")
    m.add_argument("frames", nargs="+")
    a = p.parse_args()
    if a.mode == "replay":
        res = replay(ROOT / "results" / f"case_{a.case}")
    elif a.mode == "calibrate":
        cal = calibrate(*frame(a.board), center_mm=a.center)
        cal.save(a.output)
        res = cal.audit
    else:
        cal = Calibration.load(a.calibration)
        res = [locate(cal, *frame(path), fast=True) for path in a.frames]
    print(json.dumps(res, indent=2))
