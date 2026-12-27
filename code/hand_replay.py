"""Generic gripper handshake mock. No device protocol, network or serial access."""

GRIP, RELEASE = 1, 2
FRAMES_PER_CYCLE = 11  # power-on, open, ready, then four grip and four release steps


def check():
    """Return a simulated ready / grip-done / release-done handshake for the cell."""
    return dict(
        source="simulated handshake",
        feedback=[[0.0, 161, True], [1.0, 163, GRIP], [2.0, 163, RELEASE]],
        serial=[[round(0.2 * i, 3), f"step-{i:02d}"] for i in range(FRAMES_PER_CYCLE)],
    )


if __name__ == "__main__":
    print(check())
