# Wrist-Camera Integration for a Five-Finger Doosan Cell

Where should the camera sit on a robot that uses a human-like hand? This version moves the RGB-D camera to a bracket behind the wrist of a Doosan M1013 with a Shadow Hand, checks clearance and visibility, and re-validates the full picking cycle.

[![Demo](media/demo.gif)](https://cdn.jsdelivr.net/gh/MusaevAkobirSanokulUgli/doosan-shadow-hand-wrist-camera@main/videos/Doosan_cycle.mp4)

**[Watch the full video](https://cdn.jsdelivr.net/gh/MusaevAkobirSanokulUgli/doosan-shadow-hand-wrist-camera@main/videos/Doosan_cycle.mp4)** · [Slow-motion close-up of the grasp](https://cdn.jsdelivr.net/gh/MusaevAkobirSanokulUgli/doosan-shadow-hand-wrist-camera@main/videos/Five_finger_closeup.mp4)

![Isaac Sim](https://img.shields.io/badge/Isaac_Sim-4.5-76B900) ![Python](https://img.shields.io/badge/Python-3-3776AB) ![Validation](https://img.shields.io/badge/validation-simulation-555)

## The problem

A wrist camera must see the part, stay clear of the fingers and survive the approach motion. Moving it changes the calibration, the view and the collision envelope at once, so the whole cell has to be verified again.

## How it works

```mermaid
flowchart LR
    S0["Wrist RGB-D"] --> S1
    S1["First valid detection"] --> S2
    S2["Single STOP request"] --> S3
    S3["Median of 5 fresh frames"] --> S4
    S4["XY correction"] --> S5
    S5["Grasp, proof lift, place"]
```

## Engineering highlights

- **Mount design.** The camera sits crosswise on a bracket at the back of the wrist, opposite the palm, with its long axis along the knuckle line.
- **Clearance analysis.** Scripts measure the camera, bracket and hand envelope in the USD scene.
- **ArUco toolkit.** Small tools for reading markers and walking through the pixel-to-robot calculation step by step.
- **Full re-validation.** The conveyor cycle and the five-finger contact checks were repeated with the new camera pose.

## Results

| Case | ΔX / ΔY (mm) | Vision error | Placement error |
|---|---:|---:|---:|
| 0 | +34.3 / −23.8 | 0.33 mm | 0.37 mm |
| 1 (video) | +34.3 / +15.3 | 0.31 mm | 0.37 mm |
| 2 | +34.4 / +28.2 | 0.22 mm | 0.67 mm |

| Metric | Result |
|---|---|
| Full physics cycles | 3 / 3 |
| Offline tests | 25 / 25 |

All figures come from the logs in the `results` folder.

## Scope and limitations

Simulation only. The bracket is a simulation model, not a manufacturing drawing, and must be redesigned around a real camera’s hole pattern. One bottle type and three cases were tested. Device communication is simulated: `code/hand_replay.py` is a generic handshake mock, and no hardware driver is included.

## Running it

**Offline checks (any laptop, no GPU or Isaac Sim)**

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-offline.txt
python code/laptop.py replay --case 1
python code/test_station.py
python code/learn_aruco.py --case 1 --out aruco_demo
```

**Full simulation** needs Ubuntu 22.04, an NVIDIA RTX GPU, Isaac Sim 4.5 standalone and FFmpeg. NumPy, SciPy, OpenCV (with `aruco`) and Pillow must be available in the Isaac Python environment. Developed on an RTX A6000.

```bash
export ISAAC_SIM_ROOT=/path/to/isaac-sim-standalone-4.5.0-linux-x86_64
export ISAAC_ASSETS=/path/to/Assets/Isaac/4.5
bash isaac_sim/link_assets.sh
bash RUN_DEMO.sh --case 1
```

## Repository guide

| Path | Contents |
|---|---|
| `code/wrist.py` | Camera bracket geometry |
| `code/clearance.py, code/inspect_mount.py` | Clearance and mount checks |
| `code/learn_aruco.py, code/read_marker.py` | ArUco tools |
| `code/vision.py` | Calibration and bottle detection |
| `code/demo.py` | Full simulated cycle |
| `results/` | Metrics, contacts, scene dimensions |

## Related work

This is one of three variants of the same conveyor cell:

- [doosan-allegro-conveyor-pick-place](https://github.com/MusaevAkobirSanokulUgli/doosan-allegro-conveyor-pick-place): four-finger Allegro Hand baseline
- [doosan-shadow-hand-five-finger-grasp](https://github.com/MusaevAkobirSanokulUgli/doosan-shadow-hand-five-finger-grasp): five-finger Shadow Hand with per-finger contact checks

## Third-party components

Robot geometry comes from the official [Doosan Robotics repository](https://github.com/DoosanRobotics/doosan-robot2) under BSD-3-Clause (`isaac_sim/DOOSAN_LICENSE.txt`). NVIDIA robot assets are not redistributed; they load from your own Isaac Sim asset pack.

## Author

**Akobir Musaev**, Physical AI and robotics developer. [More projects on GitHub](https://github.com/MusaevAkobirSanokulUgli)
