"""Laptop / PLC / robot contract. Pure in-memory endpoints. No field IO."""

from dataclasses import dataclass
import numpy as np
from vision import REF_MM


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class Belt:
    """Process stop only. Real PLC must independently monitor drive and interlocks."""

    def __init__(self):
        self.request = None
        self.ack = None
        self.zero = None
        self.settled = False
        self.writes = 0
        self.fault = False
        self.clear = False

    def stop(self, t):
        if self.request is None:
            self.request = t
            self.writes += 1

    def sample(self, t, drive_ack, speed_mm_s, healthy=True):
        if self.request is None:
            return False
        if (
            self.fault
            or not healthy
            or not np.isfinite(speed_mm_s)
            or (self.zero is None and t - self.request > 1.5)
            or (self.ack is not None and not drive_ack)
        ):
            self.fault = True
            raise ValueError("Stop timeout or drive fault")
        if drive_ack and self.ack is None:
            self.ack = t
        if drive_ack and abs(speed_mm_s) < 1.0:
            if self.zero is None:
                self.zero = t
        else:
            if self.zero is not None:
                self.fault = True
                raise ValueError("Belt restarted")
        self.settled = self.zero is not None and t - self.zero >= 0.30
        return self.settled

    def finish(self, placed, clear):
        require(
            not self.fault
            and self.settled
            and self.zero is not None
            and placed
            and clear,
            "Keep stop latched",
        )
        self.clear = True  # permission only. New cycle requires external reset.


@dataclass(frozen=True)
class Packet:
    seq: int
    dx: int
    dy: int

    def words(self):
        return [self.seq, self.dx & 65535, self.dy & 65535, 1]


class Laptop:
    def __init__(self, plc, seq=1):
        self.plc = plc
        self.seq = seq
        self.fresh = []
        self.first = None
        self.sent = False
        self.last = -1

    def process(self, t, hit, settled):
        require(
            t > self.last and not self.sent and not self.plc.fault,
            "Stale or duplicate frame",
        )
        self.last = t
        if self.first is None:
            if hit is not None:
                self.plc.stop(t)
                self.first = hit
            return
        if not settled:
            return
        require(
            self.plc.zero is not None and t - self.plc.zero >= 0.30 and hit is not None,
            "Lost part or premature frame",
        )
        self.fresh.append(hit["xy_mm"])
        if len(self.fresh) < 5:
            return
        a = np.array(self.fresh)
        require(
            np.isfinite(a).all() and np.max(np.ptp(a, axis=0)) < 1.0,
            "Position not stable",
        )
        dx, dy = np.rint((np.median(a, axis=0) - REF_MM) * 10).astype(int)
        self.sent = True
        return Packet(self.seq, int(dx), int(dy))


class Robot:
    """Local robot recipe. X/Y are base-frame deltas, Z never crosses the wire."""

    def __init__(self):
        self.pick_z_mm = 94.0
        self.place_mm = np.array([780.0, -275.0, 94.0])
        self.ack = 0

    def receive(self, words, plc, master_ok, ready, age_s):
        require(
            len(words) == 4 and all(type(w) is int and 0 <= w <= 65535 for w in words),
            "Word range",
        )
        seq, x, y, valid = words
        require(
            seq == self.ack + 1 and valid == 1 and 0 <= age_s < 0.25, "Sequence or age"
        )
        require(
            master_ok
            and ready
            and plc.settled
            and plc.zero is not None
            and not plc.fault
            and not plc.clear
            and plc.request is not None
            and plc.ack is not None,
            "Interlock",
        )
        off = np.array([u if u < 32768 else u - 65536 for u in (x, y)]) / 10
        require(np.all(abs(off) <= [70, 50]), "Pick window")
        self.ack = seq
        return np.r_[REF_MM + off, self.pick_z_mm] * 0.001


class VirtualRegisters:
    """Proposed process data, private mock range ONLY. Doosan field map is site-specific."""

    SEQ, DX, DY, VALID, ACK = 200, 201, 202, 203, 204

    def __init__(self):
        self.data = {i: 0 for i in range(200, 205)}
        self.writes = []

    def write(self, address, value):
        require(
            address in self.data and type(value) is int and 0 <= value <= 65535,
            "Register",
        )
        self.data[address] = value
        self.writes.append([address, value])

    def publish(self, packet):
        require(
            not self.data[self.VALID] and self.data[self.ACK] == packet.seq - 1,
            "Outstanding command",
        )
        self.write(self.VALID, 0)
        for address, value in zip(
            [self.SEQ, self.DX, self.DY, self.VALID], packet.words()
        ):
            self.write(address, value)

    def read(self):
        # A live adapter must verify matching headers before and after reading the payload.
        require(self.data[self.VALID] == 1, "Partial packet")
        return [self.data[i] for i in (self.SEQ, self.DX, self.DY, self.VALID)]

    def complete(self, ack):
        require(ack == self.data[self.SEQ] and self.data[self.VALID], "ACK mismatch")
        self.write(self.ACK, ack)
        self.write(self.VALID, 0)
