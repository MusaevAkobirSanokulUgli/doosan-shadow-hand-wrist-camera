"""Record actual finger/bottle contacts from each PhysX substep."""

from pxr import PhysxSchema, PhysicsSchemaTools
from omni.physx import get_physx_simulation_interface
from functools import lru_cache

DIGIT = {"ff": "index", "mf": "middle", "rf": "ring", "lf": "little", "th": "thumb"}


@lru_cache(None)
def path(actor):
    return str(PhysicsSchemaTools.intToSdfPath(actor))


class FingerContacts:
    def __init__(self, bottle):
        PhysxSchema.PhysxContactReportAPI.Apply(bottle).CreateThresholdAttr().Set(0.0)
        self.current = set()
        self.records = []
        self.subscription = (
            get_physx_simulation_interface().subscribe_contact_report_events(
                self.update
            )
        )

    def update(self, headers, contacts):
        for h in headers:
            if h.num_contact_data == 0:
                continue
            a, b = path(h.actor0), path(h.actor1)
            if "/World/Bottle" not in (a, b):
                continue
            other = b if a == "/World/Bottle" else a
            if "/Hand/robot0_" not in other:
                continue
            name = DIGIT.get(other.split("robot0_")[-1][:2])
            if name is None:
                continue
            for index in range(
                h.contact_data_offset, h.contact_data_offset + h.num_contact_data
            ):
                if contacts[index].separation <= 0.0002:
                    self.current.add(name)
                    break

    def sample(self):
        self.records.append(sorted(self.current))

    def summary(self, n):
        frames = self.records[-n:]
        return dict(
            steps=len(frames),
            five_together=sum(len(f) == 5 for f in frames),
            per_digit={name: sum(name in f for f in frames) for name in DIGIT.values()},
        )
