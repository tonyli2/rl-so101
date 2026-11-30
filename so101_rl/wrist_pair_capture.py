"""Paired wrist-camera capture: real wrist/overhead frames with the cube held between the open jaws.

The arm (torque on) visits grasp-height poses taken from real policy runs, approaching each from
above. At each pose, slide the cube by hand so it sits on the table centred between the open jaws,
square to them, and press Enter; the script saves both undistorted frames and the measured joints.
Then take the cube away and press Enter again before the arm moves on. Because the cube's pose
relative to the jaws is then known, wrist_pair_fit.py can render the sim at the same joints and fit
the wrist camera's mount pose (and check the overhead camera's view of the cube against the arm's
kinematics).

    python wrist_pair_capture.py --check                  # sim-only path / clearance check
    python wrist_pair_capture.py --overhead 0 --wrist 1   # live capture

Ctrl-C at any prompt: the arm goes back up, home, and to its start pose.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

if os.uname().sysname == "Darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")

import mujoco
import numpy as np

from envs import HOME_DEG, So101World, prepare_mounted
from run_real import SIM_MINUS_REAL_DEG

# Sim-convention joints (pan, lift, elbow, flex, roll, gripper 0-100) at the moment the policy started
# closing in the 2026-11-29 real runs, lowered with the shoulder lift until the sim puts the lowest
# jaw point 0.8 cm above the table (so the 3 cm cube sits between the jaws even if the real arm is
# ~1 cm higher), with the gripper opened to 40 for easier cube placement.
POSES = [
    (6.7, 18.1, 7.2, 33.2, -165.0, 40), (14.5, 9.5, 18.6, 35.0, -169.8, 40), (6.0, 21.3, 6.4, 21.1, -159.2, 40),
    (2.6, 10.9, 16.8, 33.9, -167.4, 40), (4.5, 2.2, 27.4, 38.2, -171.0, 40), (12.5, 10.3, 17.4, 34.9, -165.8, 40),
    (2.7, 10.2, 17.3, 35.9, -165.8, 40), (-1.3, 13.3, 13.0, 36.9, -169.2, 40),
    (2.7, 11.5, 17.3, 28.0, -165.8, 40), (2.7, 9.7, 17.3, 44.0, -165.8, 40),  # wrist-flex variations
]
LIFT_UP = -15.0  # approach / retreat: same pose with the shoulder lifted this much (deg, negative = up)
MIN_TIP = 0.003  # lowest jaw point must stay this far above the table (m), in the pose and on the way


class Tips:
    def __init__(self, world: So101World):
        self.w, m = world, world.model
        bodies = {m.body("gripper").id, m.body("moving_jaw_so101_v1").id}
        self.geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        self.verts = {g: m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:
                                     m.mesh_vertadr[m.geom_dataid[g]] + m.mesh_vertnum[m.geom_dataid[g]]].astype(np.float64)
                      for g in self.geoms}

    def lowest(self, deg_sim) -> float:
        self.w.reset(self.w.deg_to_ctrl(np.asarray(deg_sim, float)))
        d = self.w.data
        return float(min(d.geom_xpos[g][2] + (self.verts[g] * d.geom_xmat[g][6:9]).sum(1).min() for g in self.geoms))


def raised(p) -> np.ndarray:
    q = np.asarray(p, float).copy()
    q[1] += LIFT_UP
    return q


def check(tips: Tips) -> None:
    home = np.asarray(HOME_DEG, float)
    bad = []
    for p in POSES:
        p = np.asarray(p, float)
        legs = [(home, raised(p)), (raised(p), p)]
        path = [a + (b - a) * s for a, b in legs for s in np.linspace(0, 1, 25)]
        low = min(tips.lowest(q) for q in path)
        print(f"pose {np.round(p, 1)}: lowest jaw point {tips.lowest(p) * 100:+.1f} cm at the pose, "
              f"{low * 100:+.1f} cm on the way")
        if low < MIN_TIP:
            bad.append(p)
    if bad:
        raise SystemExit(f"{len(bad)} poses come within {MIN_TIP * 100:.1f} cm of the table; refusing")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default="/dev/tty.usbmodem5B790810461")
    parser.add_argument("--overhead", type=int, default=0)
    parser.add_argument("--wrist", type=int, default=1)
    parser.add_argument("--move-seconds", type=float, default=6.0)
    parser.add_argument("--check", action="store_true", help="sim path/clearance check only; no hardware")
    parser.add_argument("--out", type=Path, default=Path("outputs/wrist_pair") / time.strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()

    prepare_mounted(rebuild=True)
    check(Tips(So101World()))
    if args.check:
        return

    import cv2

    from run_real import Camera, connect_live, move_to, read_deg

    off = np.asarray(SIM_MINUS_REAL_DEG, float)
    to_real = lambda d: np.asarray(d, float) - off  # noqa: E731
    args.out.mkdir(parents=True, exist_ok=True)
    cams = {"overhead": Camera(args.overhead, "overhead"), "wrist": Camera(args.wrist, "wrist")}
    robot = connect_live(args.port, 10.0)
    if not robot.bus.is_calibrated:
        raise RuntimeError("motor calibration does not match follower.json")
    rest = read_deg(robot)
    log = {"sim_minus_real": off.tolist(), "rest_real": rest.tolist(), "poses": []}
    low = None  # the pose the arm is down at (None when it is raised or at HOME)
    try:
        print("Keep the cube OFF the table area under the arm while it moves.", flush=True)
        move_to(robot, to_real(HOME_DEG), args.move_seconds)
        for i, p in enumerate(POSES):
            print(f"\n[{i + 1}/{len(POSES)}] moving to {p}", flush=True)
            move_to(robot, to_real(raised(p)), args.move_seconds)
            low = p
            move_to(robot, to_real(p), 3.0)
            input("   Slide the cube between the open jaws: centred, flat on the table, square to the jaws. Enter = capture ")
            time.sleep(0.8)
            real = np.mean([read_deg(robot) for _ in range(10)], axis=0)
            for name, cam in cams.items():
                raw, _ = cam.read()
                cv2.imwrite(str(args.out / f"p{i:02d}_{name}.png"), cv2.undistort(raw, cam.K, cam.D, None, cam.K))
            log["poses"].append({"tag": f"p{i:02d}", "commanded_sim": list(p), "measured_real": real.tolist(),
                                 "measured_sim": (real + off).tolist()})
            (args.out / "capture.json").write_text(json.dumps(log, indent=1))
            print(f"   saved p{i:02d}: measured (sim) {np.round(real + off, 1)}", flush=True)
            input("   Take the cube away from the jaws, then Enter = next pose ")
            move_to(robot, to_real(raised(p)), 3.0)
            low = None
    except KeyboardInterrupt:
        print("\nstopped by user", flush=True)
    finally:
        try:
            print("returning to rest", flush=True)
            if low is not None:
                move_to(robot, to_real(raised(low)), 3.0)
            move_to(robot, to_real(HOME_DEG), args.move_seconds)
            move_to(robot, rest, args.move_seconds)
        finally:
            robot.disconnect()
            for cam in cams.values():
                cam.close()
            (args.out / "capture.json").write_text(json.dumps(log, indent=1))
            print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
