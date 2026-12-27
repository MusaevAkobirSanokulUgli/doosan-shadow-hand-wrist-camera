"""Closed-loop Isaac Sim 4.5 run. No real robot, network, or serial access."""

import argparse, sys

parser = argparse.ArgumentParser()
parser.add_argument("--record", action="store_true")
parser.add_argument("--case", type=int, choices=[0, 1, 2], default=1)
args = parser.parse_args()
sys.argv = sys.argv[:1]
from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "anti_aliasing": 0,
        "extra_args": ["--/app/asyncRendering=false"],
    }
)
from optics import *
from policy import *

from controller import VirtualRegisters, Belt, Laptop, Robot, require
from vision import calibrate, locate
from monitor import Monitor
from hand_replay import check


def go():
    idx = args.case
    run = ROOT / "results" / f"case_{idx}"
    run.mkdir(parents=True, exist_ok=True)
    w = Cell(HOME, (1.20, [0.006, 0.045, 0.058][idx]))
    o = Optics(w, idx)
    w.start()
    o.start()
    mon = Monitor(w, o, args.record)
    w.hook = mon
    contact_start = len(w.contact.records)
    plc = Belt()
    laptop = Laptop(plc)
    robot = Robot()
    events = []

    def now():
        return round(w.w.current_time - mon.t0, 6)

    def event(name, **fields):
        row = dict(time_s=now(), event=name, **fields)
        print("EVENT", row, flush=True)
        events.append(row)

    def save(name, rgb, d):
        np.savez_compressed(run / (name + ".npz"), rgb=rgb, d=d)

    def hide():
        for key in ["CalibrationBoard", "Column", "Panel"]:
            UsdGeom.Imageable(w.stage.GetPrimAtPath("/World/" + key)).MakeInvisible()

    try:
        hand = check()
        (run / "hand_mock.json").write_text(json.dumps(hand, indent=2))
        rgb, d = o.shot()
        cal = calibrate(rgb, d)
        save("board", rgb, d)
        cal.save(run / "map.npz")
        event("MASTER_CALIBRATED", **cal.audit)
        mon.phase(
            0,
            "Master calibration",
            ("Fit / check", f"{cal.audit['fit']} / {cal.audit['held_out']} corners"),
            ("Check RMS", f"{cal.audit['rms_mm']:.2f} mm"),
            ("Plane", "Cap top"),
            ("Camera mount", "Dorsal  90 deg"),
        )
        if args.record:
            o.mount_view(0)
            o.render()
        w.hold(480)
        hide()
        o.overview()
        o.render(12)
        event("HAND_READY_MOCK", coil=161)
        mon.phase(
            1,
            "Waiting for bottle",
            ("Belt direction", "Base -X"),
            ("Station", "Master"),
            ("Recipe", "Orange / blue cap"),
        )
        speed = 0.0
        packet = None
        for k in range(75):
            if plc.request is None:
                speed = min(0.14, speed + 0.02)
            else:
                speed = max(0, speed - 0.02)
            w.motor.Set(Gf.Vec3f(-speed, 0, 0))
            w.hold(24)
            ack = plc.request is not None and now() > plc.request
            settled = plc.sample(now(), ack, abs(float(w.motor.Get()[0])) * 1000)
            if plc.request is not None and not settled:
                mon.phase(
                    1,
                    "Braking" if speed > 0.0001 else "Settling",
                    ("Stop request", "LATCHED"),
                    ("Drive ACK", str(ack)),
                    ("Belt setpoint", f"{speed * 1000:.0f} mm/s"),
                )
                continue
            rgb, d = o.shot()
            hit = locate(cal, rgb, d)
            packet = laptop.process(now(), hit, settled)
            if hit is None:
                continue
            snap = rgb.copy()
            point = tuple(np.rint(hit["uv"]).astype(int))
            cv2.circle(snap, point, 34, (80, 255, 175), 2)
            cv2.drawMarker(snap, point, (255, 244, 120), cv2.MARKER_CROSS, 24, 2)
            if not settled:
                event("STOP_REQUEST", **hit)
                save("trigger", rgb, d)
                mon.phase(
                    1,
                    "First detection",
                    ("STOP_REQ", "1"),
                    ("Position", "Discard for pick"),
                )
            else:
                save("fresh" + str(len(laptop.fresh)), rgb, d)
                mon.snap = snap
                mon.phase(
                    1,
                    "New observations",
                    ("Belt", "Stationary"),
                    ("Fresh frames", f"{len(laptop.fresh)} / 5"),
                )
            if packet:
                break
        require(packet is not None, "Inspection timeout")
        master_delta = err(read(w.f), MASTER)
        at_master = (
            np.linalg.norm(master_delta[:3]) < 0.001
            and np.linalg.norm(master_delta[3:]) < 0.002
        )
        bus = VirtualRegisters()
        bus.publish(packet)
        target = robot.receive(bus.read(), plc, at_master, hand["feedback"][0][2], 0.0)
        bus.complete(robot.ack)
        event(
            "XY_ACCEPTED",
            writes=bus.writes,
            words=packet.words(),
            ack=robot.ack,
            target_mm=(target * 1000).tolist(),
            first_to_final_mm=float(
                np.linalg.norm(
                    np.array(laptop.first["xy_mm"]) - np.median(laptop.fresh, axis=0)
                )
            ),
        )
        stat = [
            ("Base dX", f"{packet.dx / 10:+.1f} mm"),
            ("Base dY", f"{packet.dy / 10:+.1f} mm"),
            ("Robot Z", "94.0 mm"),
            ("Travel after STOP", f"{events[-1]['first_to_final_mm']:.1f} mm"),
        ]
        mon.phase(1, "Offset accepted", *stat)

        def supervise(cell):
            # Poll the simulated surface while the robot owns the stopped cell.
            plc.sample(now(), True, 1000 * abs(float(cell.motor.Get()[0])))
            mon(cell)

        w.hook = supervise
        if args.record:
            o.mount_view(1)
            o.render()
        w.hold(384)
        if args.record:
            o.overview()
            o.render()
        g = grasp(target)
        pre = g.copy()
        pre[1, 3] -= 0.13
        high = pre.copy()
        high[2, 3] += 0.32
        q = ik(high, [0, 0.4, 1.8, 3, 1, 0])
        mon.phase(2, "Wrist rotation", *stat)
        w.move(q, OPEN, 528)
        mon.phase(2, "Side approach", *stat[:3])
        mon.target = target
        w.line(pre, 384)
        if args.record:
            o.overview(True)
            o.render()
        w.line(g, 360)
        w.hold(60)
        tcp = project(read(w.p), G)
        error = np.linalg.norm(tcp - target) * 1000
        require(error < 5, "TCP deviation")
        b0 = read(w.b)
        event("GRIP_REQUEST", hr162=1, tcp_error_mm=float(error))
        mon.phase(
            3,
            "Power grasp",
            ("Hand model", "Shadow Hand"),
            ("HR 162", "1   GRIP"),
            ("Finger joints", "22 active"),
            ("TCP error", f"{error:.2f} mm"),
        )
        w.move(w.q[:6], PARTIAL, 180)
        w.hold(24)
        w.move(w.q[:6], CLOSE, 100)
        w.hold(512)
        closure = w.contact.summary(96)
        event("CONTACT_VERIFIED", **closure)
        require(closure["five_together"] >= 80, "Incomplete five-finger enclosure")
        relative = inv(read(w.p)) @ read(w.b)
        event("GRIP_TIMER_DONE", hr163=hand["feedback"][1][2])
        mon.target = None
        mon.phase(
            4,
            "Test lift",
            ("HR 163", "1   TIMER"),
            ("Attachment", "None"),
            ("Proof", "Measured lift"),
        )
        lift = g.copy()
        lift[2, 3] += 0.025
        w.line(lift, 168)
        w.hold(48)
        proof = read(w.b)[2, 3] - b0[2, 3]
        require(proof > 0.018, "Proof lift failed")
        lift[2, 3] += 0.115
        w.line(lift, 312)
        w.hold(120)
        event("LIFT_VERIFIED", proof_mm=round(float(proof * 1000), 3))
        if args.record:
            o.overview()
            o.render()
        mon.phase(
            4,
            "Off conveyor",
            ("Place X / Y", "780 / -275 mm"),
            ("Belt", "Stop latched"),
        )
        # Tool-specific release bias measured on a separate, fixed-target pilot.
        lift[:2, 3] += robot.place_mm[:2] * 0.001 - target[:2] + RELEASE_TRIM_MM * 0.001
        start = len(mon.trace)
        w.line(lift, 600)
        w.hold(48)
        transfer = w.contact.summary(648)
        event("TRANSFER_CONTACTS", **transfer)
        require(transfer["five_together"] >= 0.90 * 648, "Intermittent hold")
        clearance = min(p["bottle_m"][2] for p in mon.trace[start:]) - b0[2, 3]
        slip = np.linalg.norm(xyz(inv(read(w.p)) @ read(w.b)) - xyz(relative))
        require(clearance > 0.110 and slip < 0.015, "Transfer failed")
        mon.phase(
            5,
            "Lower to bench",
            ("Min. lift", f"{clearance * 1000:.1f} mm"),
            ("Slip", f"{1000 * slip:.2f} mm"),
        )
        lift[2, 3] -= 0.139
        w.line(lift, 408)
        w.hold(80)
        event("RELEASE_REQUEST", hr162=2)
        mon.phase(
            5,
            "Open fingers",
            ("HR 162", "2   RELEASE"),
            ("Place sensor", "Simulated pose"),
        )
        w.move(w.q[:6], RELAX, 110)
        w.move(w.q[:6], OPEN, 150)
        w.hold(556)
        event("RELEASE_TIMER_DONE", hr163=hand["feedback"][2][2])
        mon.phase(5, "Retract", ("HR 163", "2   TIMER"), ("Belt", "Stop latched"))
        lift[1, 3] -= 0.13
        w.line(lift, 360)
        w.hold(96)
        lift[2, 3] += 0.319
        w.line(lift, 384)
        w.move(HOME, OPEN, 576)
        w.hold(144)
        final = read(w.b)
        center = np.linalg.norm(xyz(b0)[:2] - target[:2]) * 1000
        drop = np.linalg.norm(xyz(final) * 1000 - robot.place_mm)
        back = err(read(w.f), MASTER)
        plc.finish(
            drop < 15 and final[2, 2] > 0.98,
            np.linalg.norm(back[:3]) < 0.001 and np.linalg.norm(back[3:]) < 0.002,
        )
        require(center < 5 and plc.writes == 1, "Center or stop audit")
        event("CYCLE_COMPLETE", clear=plc.clear)
        res = dict(
            case=idx,
            flange_T_camera=mount(idx).tolist(),
            hand_model="Shadow Hand, wrist replaced by M1013 flange",
            hand_joint_order=HAND,
            closure=closure,
            transfer=transfer,
            release_trim_mm=RELEASE_TRIM_MM.tolist(),
            calibration=cal.audit,
            stop_count=plc.writes,
            stop_s=plc.request,
            ack_s=plc.ack,
            zero_setpoint_s=plc.zero,
            fresh_mm=laptop.fresh,
            words=packet.words(),
            target_mm=(target * 1000).tolist(),
            preclose_mm=(xyz(b0) * 1000).tolist(),
            center_xy_error_mm=float(center),
            tcp_error_mm=float(error),
            proof_lift_mm=float(proof * 1000),
            min_transfer_lift_mm=float(clearance * 1000),
            slip_mm=float(slip * 1000),
            place_error_mm=float(drop),
            final_mm=(xyz(final) * 1000).tolist(),
            upright_cos=float(final[2, 2]),
            success=True,
        )
        mon.phase(
            5,
            "Cycle verified",
            ("Center error", f"{center:.2f} mm"),
            ("Place error", f"{drop:.2f} mm"),
            ("Stop requests", "1"),
            ("Arm", "At master"),
        )
        mon.snap = None
        w.hold(480)
        if idx == 1:
            from pxr import UsdUtils, Sdf

            file = str(ROOT / "isaac_sim/scene.usdc")
            w.stage.GetRootLayer().Export(file)
            layer = Sdf.Layer.FindOrOpen(file)
            UsdUtils.ModifyAssetPaths(
                layer,
                lambda a: (
                    "./charuco.png"
                    if a.endswith("charuco.png")
                    else "./NVIDIA_ASSETS/Isaac/Robots/ShadowHand/shadow_hand.usd"
                    if a.endswith("shadow_hand.usd")
                    else a
                ),
            )
            layer.Save()
        (run / "metrics.json").write_text(json.dumps(res, indent=2))
        print("RESULT", res, flush=True)
    except Exception as e:
        plc.stop(now())
        plc.fault = True
        event("FAULT", reason=str(e))
        raise
    finally:
        (run / "events.json").write_text(json.dumps(events, indent=2))
        (run / "contacts_240Hz.json").write_text(
            json.dumps(
                dict(
                    dt_s=DT,
                    order=["thumb", "index", "middle", "ring", "little"],
                    samples=[
                        [
                            int(n in row)
                            for n in ["thumb", "index", "middle", "ring", "little"]
                        ]
                        for row in w.contact.records[contact_start:]
                    ],
                )
            )
        )
        (run / "trace.json").write_text(json.dumps(mon.trace))
        mon.close()
        o.close()


try:
    go()
except:
    import traceback

    traceback.print_exc()
    raise
finally:
    app.close()
