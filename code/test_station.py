"""Offline regression with real rendered frames, no device IO."""

from unittest import TestCase, main
from controller import Belt, Laptop, Robot, Packet, VirtualRegisters
from laptop import frame, replay
from vision import ROOT, np, calibrate, locate
from hand_replay import check


class Tests(TestCase):
    @classmethod
    def setUpClass(cls):
        base = ROOT / "results" / "case_1"
        cls.cal = calibrate(*frame(base / "board.npz"))
        cls.rgb, cls.d = frame(base / "fresh1.npz")

    def setUp(self):
        self.b = Belt()
        self.pc = Laptop(self.b)
        self.r = Robot()
        self.hit = {"xy_mm": [812, 20]}
        self.pc.process(0, self.hit, False)

    def settle(self):
        self.b.sample(0.1, True, 0)
        self.assertTrue(self.b.sample(0.5, True, 0))

    def test_fast_equivalence(self):
        for i in range(3):
            folder = ROOT / "results" / f"case_{i}"
            cal = calibrate(*frame(folder / "board.npz"))
            for filename in ["trigger", *[f"fresh{k}" for k in range(1, 6)]]:
                pair = frame(folder / (filename + ".npz"))
                self.assertEqual(locate(cal, *pair), locate(cal, *pair, fast=True))

    def records(self):
        import json

        for i in range(3):
            folder = ROOT / "results" / f"case_{i}"
            yield tuple(
                json.loads((folder / f"{n}.json").read_text())
                for n in ["contacts_240Hz", "metrics", "events", "trace"]
            )

    def test_five_finger_physics(self):
        for raw, m, events, trace in self.records():
            self.assertEqual(
                raw["order"], ["thumb", "index", "middle", "ring", "little"]
            )
            for event, length, key in [
                ("CONTACT_VERIFIED", 96, "closure"),
                ("TRANSFER_CONTACTS", 648, "transfer"),
            ]:
                stamp = next(e["time_s"] for e in events if e["event"] == event)
                end = round(stamp / raw["dt_s"])
                flags = np.array(raw["samples"][end - length : end])
                self.assertEqual(flags.shape, (length, 5))
                self.assertEqual(int(flags.all(axis=1).sum()), m[key]["five_together"])
                self.assertGreaterEqual(
                    m[key]["five_together"],
                    length * (0.90 if key == "transfer" else 0.83),
                )
            self.assertTrue(m["success"])
            self.assertGreater(m["min_transfer_lift_mm"], 110.0)
            self.assertEqual(sum(raw["samples"][-1]), 0)
            self.assertLess(m["place_error_mm"], 15.0)

    def test_hand_articulation(self):
        for raw, m, events, trace in self.records():
            self.assertEqual(len(set(m["hand_joint_order"])), 22)
            q = np.asarray([r["joints_rad"] for r in trace])
            self.assertEqual(q.shape[1], 28)
            for code in ["FF", "MF", "RF", "LF", "TH"]:
                cols = [
                    i + 6
                    for i, n in enumerate(m["hand_joint_order"])
                    if n.startswith("robot0_" + code)
                ]
                self.assertGreater(np.ptp(q[:, cols], axis=0).max(), 0.30)

    def test_crosswise_mount(self):
        from geometry import mount

        for i, (_, m, events, _) in enumerate(self.records()):
            a = np.asarray(m["flange_T_camera"])
            np.testing.assert_allclose(a, mount(i), atol=1e-6)
            self.assertGreater(abs(a[0, 0]), 0.999)
            self.assertLess(abs(a[0, 3]), 1e-6)
            self.assertGreater(a[1, 3], 0.09)
            self.assertGreater(a[2, 2], 0.97)
            trigger = next(e for e in events if e["event"] == "STOP_REQUEST")
            self.assertGreater(trigger["xy_mm"][0] - m["target_mm"][0], 25)

    def test_housing_clearance(self):
        import json

        for i in range(3):
            report = json.loads(
                (ROOT / "results" / f"case_{i}" / "camera_clearance.json").read_text()
            )
            self.assertGreater(report["min_estimated_mm"], 5)

    def test_three_cycles(self):
        for i in range(3):
            s = replay(ROOT / "results" / f"case_{i}")
            self.assertEqual(s["stop_count"], 1)
            self.assertEqual(s["robot_local_xyz_mm"][-1], 94.0)

    def test_hand_edges(self):
        self.assertEqual(len(check()["serial"]), 11)

    def test_single_stop(self):
        self.b.stop(0.3)
        self.pc.process(0.4, self.hit, False)
        self.assertEqual((self.b.writes, self.b.request, len(self.pc.fresh)), (1, 0, 0))

    def test_no_ack(self):
        with self.assertRaises(ValueError):
            self.b.sample(1.6, False, 0)

    def test_unhealthy(self):
        with self.assertRaises(ValueError):
            self.b.sample(0.2, True, 0, False)

    def test_restarted(self):
        self.settle()
        with self.assertRaises(ValueError):
            self.b.sample(0.6, True, 30)

    def test_lost_ack(self):
        self.settle()
        with self.assertRaises(ValueError):
            self.b.sample(0.6, False, 0)

    def test_stale_capture(self):
        with self.assertRaises(ValueError):
            self.pc.process(0, self.hit, False)

    def test_lost_bottle(self):
        self.settle()
        with self.assertRaises(ValueError):
            self.pc.process(0.6, None, True)

    def test_unstable(self):
        self.settle()
        for t in range(1, 5):
            self.pc.process(t, self.hit, True)
        with self.assertRaises(ValueError):
            self.pc.process(5, {"xy_mm": [815, 20]}, True)

    def test_signed_duplicate(self):
        self.settle()
        w = Packet(1, 100, -237).words()
        self.assertTrue(
            np.allclose(
                self.r.receive(w, self.b, True, True, 0.02), [0.79, 0.0063, 0.094]
            )
        )
        with self.assertRaises(ValueError):
            self.r.receive(w, self.b, True, True, 0.02)

    def test_unsettled(self):
        self.b.sample(0.1, True, 0)
        with self.assertRaises(ValueError):
            self.r.receive([1, 100, 0, 1], self.b, True, True, 0.01)

    def test_invalid_commands(self):
        self.settle()
        for word, m, h, age in [
            ([1, 1000, 20, 1], True, True, 0),
            ([1, 200, 43, 0], True, True, 0),
            ([1, 0, 0, 1], False, True, 0),
            ([1, 0, 0, 1], True, False, 0),
            ([1, 0, 0, 1], True, True, 0.5),
        ]:
            with self.assertRaises(ValueError):
                self.r.receive(word, self.b, m, h, age)

    def test_register_integrity(self):
        bus = VirtualRegisters()
        bus.write(200, 1)
        with self.assertRaises(ValueError):
            bus.read()
        bus.publish(Packet(1, 340, 153))
        with self.assertRaises(ValueError):
            bus.complete(2)
        self.assertEqual(bus.read(), [1, 340, 153, 1])

    def test_camera_moved(self):
        with self.assertRaises(ValueError):
            locate(self.cal, np.roll(self.rgb, 7, axis=1), self.d)

    def test_swap_real_mount(self):
        foreign = frame(ROOT / "results" / "case_2" / "fresh1.npz")
        with self.assertRaises(ValueError):
            locate(self.cal, *foreign)

    def test_missing_depth(self):
        with self.assertRaises(ValueError):
            locate(self.cal, self.rgb, np.zeros_like(self.d))

    def test_wrong_height(self):
        with self.assertRaises(ValueError):
            locate(self.cal, self.rgb, self.d + 0.01)

    def test_invalid_board(self):
        with self.assertRaises(ValueError):
            calibrate(self.rgb, self.d)

    def test_not_clear(self):
        self.settle()
        with self.assertRaises(ValueError):
            self.b.finish(True, False)


if __name__ == "__main__":
    main(verbosity=2)
