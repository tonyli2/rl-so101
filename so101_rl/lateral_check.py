"""Sideways (pan) calibration check: does the sim put the gripper where the real cube is, left to right?

Torque stays OFF. For each pose:
  1. place the cube on the table, keep the arm clear of it, press Enter: the overhead camera finds the
     red cube and back-projects it onto the cube-top plane through the sim's overhead camera
     (current refit pose, measured K/D);
  2. move the arm by hand until the open jaws straddle the cube, centred, fingertips near the table,
     hold still, press Enter: the joint readings (sim = real + offset) give the sim gripper position.
Repeat from the robot's far right to its far left (6-10 poses, near and far). A correct calibration
gives about 0 everywhere. For each pose the script prints the pan correction that would rotate the
sim gripper onto the cube, and at the end it fits that correction as offset + scale x pan:
a scale that differs from 0 means the error grows toward one side (the real arm fails progressively
toward the robot's left).

    python lateral_check.py --overhead 0          # Enter = next step, q + Enter = finish
    python lateral_check.py --analyze outputs/lateral_check/<file>.json
    python lateral_check.py --from-alignment outputs/real_alignment/real-pickplace-1.json
The last form runs the same fit on real_grasp_alignment.py's teleoperated grasps.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "cgl" if sys.platform == "darwin" else "wgl")

import cv2
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
CUBE_TOP_Z = 0.03


def pan_axis_xy(w) -> np.ndarray:
    m, d = w.model, w.data
    mujoco.mj_forward(m, d)
    return d.xanchor[m.joint("shoulder_pan").id][:2].copy()


def analyse(w, poses: list[dict], offsets: np.ndarray) -> dict:
    """poses: {"real_deg": [...], "cube_xy": [x, y]}. Per-pose errors and the pan fit."""
    axis = pan_axis_xy(w)
    rows = []
    for p in poses:
        deg = np.asarray(p["real_deg"], float) + offsets
        site = w.fk(w.deg_to_ctrl(deg))
        c, s = np.asarray(p["cube_xy"]) - axis, site[:2] - axis
        corr = float(np.rad2deg(np.arctan2(c[1], c[0]) - np.arctan2(s[1], s[0])))  # + = rotate sim toward +y
        rows.append({"pan_sim_deg": float(deg[0]), "pan_correction_deg": (corr + 180) % 360 - 180,
                     "reach_error_mm": float((np.linalg.norm(s) - np.linalg.norm(c)) * 1000),
                     "error_xy_mm": ((site[:2] - np.asarray(p["cube_xy"])) * 1000).tolist(),
                     "cube_y_m": float(p["cube_xy"][1])})
    pan = np.array([r["pan_sim_deg"] for r in rows])
    corr = np.array([r["pan_correction_deg"] for r in rows])
    out = {"rows": rows, "pan_axis_xy": axis.tolist()}
    if len(rows) >= 3:
        A = np.stack([np.ones_like(pan), pan], 1)
        (b0, b1), *_ = np.linalg.lstsq(A, corr, rcond=None)
        resid = corr - A @ np.array([b0, b1])
        se = np.sqrt(resid @ resid / max(1, len(pan) - 2) / ((pan - pan.mean()) ** 2).sum())
        out.update({"fit_offset_deg": float(b0), "fit_scale_per_deg": float(b1), "fit_scale_se": float(se),
                    "residual_rms_deg": float(np.sqrt((resid ** 2).mean()))})
    return out


def report(res: dict) -> None:
    rows = res["rows"]
    corr = np.array([r["pan_correction_deg"] for r in rows])
    reach = np.array([r["reach_error_mm"] for r in rows])
    print(f"\n{len(rows)} poses: pan correction needed {corr.mean():+.2f} deg mean (sd {corr.std():.2f}); "
          f"reach error {reach.mean():+.1f} mm mean (sd {reach.std():.1f})")
    if "fit_scale_per_deg" in res:
        pan = np.array([r["pan_sim_deg"] for r in rows])
        b0, b1, se = res["fit_offset_deg"], res["fit_scale_per_deg"], res["fit_scale_se"]
        print(f"fit: correction = {b0:+.2f} deg {b1:+.4f} x pan (se {se:.4f}); residual rms {res['residual_rms_deg']:.2f} deg")
        for p in (pan.min(), 0.0, pan.max()):
            print(f"   at pan {p:+6.1f} deg the sim needs {b0 + b1 * p:+.2f} deg (~{np.deg2rad(b0 + b1 * p) * 250:+.1f} mm at 25 cm reach)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default="/dev/tty.usbmodem5B790810461")
    parser.add_argument("--overhead", type=int, help="OpenCV index of the overhead camera (recording mode)")
    parser.add_argument("--out", type=Path, default=HERE / "outputs" / "lateral_check" / f"{time.strftime('%Y%m%d-%H%M%S')}.json")
    parser.add_argument("--analyze", type=Path, help="re-fit a file this script saved")
    parser.add_argument("--from-alignment", type=Path, help="fit real_grasp_alignment.py's grasps instead")
    args = parser.parse_args()

    import run_real
    from envs import So101World, prepare_mounted
    from real_grasp_alignment import backproject, red_blob

    prepare_mounted(rebuild=True)
    w = So101World()
    offsets = np.asarray(run_real.load_sim_offsets(), float)

    if args.from_alignment:
        rows = json.loads(args.from_alignment.read_text())["rows"]
        poses = [{"real_deg": r["joints_real_deg"], "cube_xy": r["real_cube_xy"]} for r in rows]
    elif args.analyze:
        poses = json.loads(args.analyze.read_text())["poses"]
    else:
        if args.overhead is None:
            parser.error("--overhead is required to record")
        m, d = w.model, w.data
        mujoco.mj_forward(m, d)
        cid = m.camera("overhead").id
        cam_pos, cam_mat = d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3).copy()
        cam = run_real.Camera(args.overhead, "overhead")
        robot = run_real.make_robot(args.port, None)
        robot.bus.connect()  # read-only: torque is never enabled
        poses = []
        print("Torque is OFF. Work from the robot's far right to its far left. 'q' + Enter to finish.")
        try:
            while True:
                if input(f"pose {len(poses) + 1}: place the cube, keep the arm clear, Enter> ").strip().lower() == "q":
                    break
                raw, _ = cam.read()
                und = cv2.undistort(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), cam.K, cam.D, None, cam.K)
                blob = red_blob(und)
                if blob is None:
                    print("   no red cube found in the overhead image; try again")
                    continue
                cube = backproject(blob[0], blob[1], cam.K, cam_pos, cam_mat, CUBE_TOP_Z)[:2]
                input("   now put the open jaws around the cube, centred, hold still, Enter> ")
                deg = np.mean([run_real.read_deg(robot) for _ in range(10)], axis=0)
                poses.append({"real_deg": deg.tolist(), "cube_xy": cube.tolist(), "cube_px": blob[:2]})
                r = analyse(w, poses[-1:], offsets)["rows"][0]
                print(f"   cube at ({cube[0]:.3f}, {cube[1]:+.3f}) m; sim gripper off by {np.round(r['error_xy_mm'])} mm; "
                      f"pan correction {r['pan_correction_deg']:+.2f} deg, reach {r['reach_error_mm']:+.0f} mm")
        finally:
            robot.bus.disconnect(disable_torque=False)
            cam.close()

    res = analyse(w, poses, offsets)
    report(res)
    if not args.analyze and not args.from_alignment:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"sim_minus_real_deg": offsets.tolist(), "poses": poses, **res}, indent=1))
        print("saved", args.out)


if __name__ == "__main__":
    main()
