"""Encode actual Isaac RGB cameras with synchronized measurements."""

from cell import *
import cv2, subprocess
from PIL import Image, ImageDraw, ImageFont
import functools


@functools.lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans"
        + ("-Bold" if bold else "")
        + ".ttf",
        size,
    )


BG = "#0C1823"
CARD = "#14283A"
TEXT = "#E6F1F6"
MUTED = "#98B0C2"
MINT = "#64E3C1"
GOLD = "#F6C25D"


class Monitor:
    def __init__(self, w, o, record):
        self.record = record
        self.o = o
        self.stage = 0
        self.name = "Hand-eye capture"
        self.frame = 0
        self.stats = []
        self.t0 = w.w.current_time
        self.snap = None
        self.target = None
        self.trace = []
        self.pictures = set()
        if record:
            self.proc = subprocess.Popen(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "1440x900",
                    "-r",
                    "10",
                    "-i",
                    "-",
                    "-an",
                    "-vcodec",
                    "libx264",
                    "-threads",
                    "4",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(ROOT / "videos/Doosan_cycle.mp4"),
                ],
                stdin=subprocess.PIPE,
            )

    def phase(self, i, name, *stats):
        self.stage = i
        self.name = name
        self.stats = stats

    def __call__(self, w):
        self.frame += 1
        if self.frame % 24:
            return
        t = w.w.current_time - self.t0
        B = read(w.b)
        pos = xyz(B)
        palm = read(w.p)
        tcp = project(palm, G)
        self.trace.append(
            dict(
                t=round(t, 5),
                phase=self.name,
                bottle_m=pos.tolist(),
                grasp_m=tcp.tolist(),
                upright_cos=float(B[2, 2]),
                contacts=sorted(w.contact.current),
                joints_rad=w.robot.get_joint_positions()[0, w.ids].tolist(),
            )
        )
        if not self.record:
            return
        self.o.render(2)
        main = self.o.main()
        eye = self.snap if self.snap is not None else self.o.cam.get_rgba()[:, :, :3]
        grasp_view = self.name in ("Power grasp", "Test lift") or (
            self.name == "Side approach" and tcp[2] < 0.105
        )
        if grasp_view:
            eye = self.o.detail.get_rgba()[:, :, :3]
        img = Image.new("RGB", (1440, 900), BG)
        d = ImageDraw.Draw(img)

        def label(x, y, s, size=18, color=TEXT, bold=False):
            d.text((x, y), s, font=font(size, bold), fill=color)

        label(28, 17, "21    /    PHYSICAL AI     +     ROBOTICS LAB", 15, MINT, True)
        label(26, 40, "Doosan M1013   /   Wrist-mounted RGB-D", 31, TEXT, True)
        label(1040, 22, "ISAAC SIM   4.5", 16, MUTED, True)
        label(1284, 19, f"{t:05.1f} s", 25, GOLD, True)
        img.paste(Image.fromarray(main), (0, 96))
        d.rectangle((974, 96, 1439, 816), fill=CARD)
        img.paste(
            Image.fromarray(np.ascontiguousarray(eye)).resize((444, 333)), (985, 107)
        )
        label(
            996,
            450,
            "SECOND VIEW   /   BACK OF HAND"
            if grasp_view
            else "WRIST RGB   /   LAST DETECTION"
            if self.snap is not None
            else "WRIST RGB   /   RENDERED",
            14,
            MUTED,
            True,
        )
        label(995, 484, self.name, 25, MINT, True)
        rows = list(self.stats)
        if grasp_view or self.name in (
            "Off conveyor",
            "Lower to bench",
            "Open fingers",
        ):
            order = ["thumb", "index", "middle", "ring", "little"]
            rows = [("Bottle contacts", f"{len(w.contact.current)} / 5")] + rows[:2]
            for ix, key in enumerate(order):
                x = 990 + ix * 88
                active = key in w.contact.current
                d.rounded_rectangle(
                    (x, 764, x + 78, 799), radius=6, fill=MINT if active else BG
                )
                d.text(
                    (x + 39, 781),
                    key.capitalize(),
                    font=font(14, True),
                    fill=BG if active else MUTED,
                    anchor="mm",
                )
        if self.target is not None and not grasp_view:
            off = (self.target - tcp) * 1000
            rows += [("TCP to target / mm", " ".join("%+.1f" % x for x in off))]
        rows += [
            ("Bottle body Z", f"{1000 * pos[2]:.1f} mm"),
            (
                "Upright tilt",
                f"{np.degrees(np.arccos(np.clip(B[2, 2], -1, 1))):.2f} deg",
            ),
        ]
        for k, (a, b) in enumerate(rows[:7]):
            y = 539 + 38 * k
            label(995, y, a, 16, MUTED)
            d.text((1418, y), str(b), font=font(16, True), fill=TEXT, anchor="ra")
        for k, name in enumerate(
            [
                "01  CALIBRATE",
                "02  STOP + MEASURE",
                "03  ALIGN",
                "04  GRASP",
                "05  LIFT",
                "06  PLACE",
            ]
        ):
            x = 18 + k * 237
            d.rectangle((x, 836, x + 218, 840), fill=MINT if self.stage >= k else CARD)
            label(x, 854, name, 16, TEXT if self.stage == k else MUTED, True)
        if (
            self.name == "Power grasp"
            and len(w.contact.current) == 5
            and "grip5" not in self.pictures
            and w.contact.summary(60)["five_together"] == 60
        ):
            img.save(ROOT / "documentation/images/Five_finger_contact.jpg", quality=96)
            self.pictures.add("grip5")
        if self.name not in self.pictures:
            img.save(
                ROOT
                / "documentation/images"
                / f"phase_{self.stage}_{self.name.replace(' ', '_')}.jpg",
                quality=92,
            )
            self.pictures.add(self.name)
        self.proc.stdin.write(img.tobytes())

    def close(self):
        if self.record:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError("Video encoding failed")
