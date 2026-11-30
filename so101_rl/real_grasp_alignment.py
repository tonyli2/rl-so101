"""Does the sim's joint/camera calibration put the gripper where the real cube was?

Uses a real teleoperated dataset (LeRobot v3: data parquet with joint readings + overhead video). For
each episode:

* the real cube's start position: the red blob in the first undistorted overhead frame, back-projected
  through the sim's overhead camera (current refit pose, measured K) onto the cube-top plane;
* the grasp: the frame where the jaws finish closing on the cube (gripper reading settles after its
  widest opening); the sim gripper site position there from forward kinematics of the real joint
  readings converted with the shared sim offsets (sim = real + offset).

A human grasp centres the jaws on the cube, so with a perfect calibration sim gripper xy = real cube
xy up to the operator's few-mm variation. A gap that grows with cube position (e.g. toward the robot's
left) points to a systematic error: a joint scale/offset (pan especially) or the camera pose.

    python real_grasp_alignment.py --data <dir>/data.parquet --episodes <dir>/episodes.parquet --video <dir>/overhead.mp4
Writes outputs/real_alignment/<name>.json and a plot.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "cgl" if sys.platform == "darwin" else "wgl")

import cv2
import mujoco
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAL = HERE.parent / "lerobot-tabletop" / "mounts" / "calibration"
CUBE_TOP_Z = 0.03  # the blob is mostly the top face


def red_blob(rgb: np.ndarray) -> tuple[float, float, int] | None:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = (((hsv[..., 0] < 8) | (hsv[..., 0] > 172)) & (hsv[..., 1] > 120) & (hsv[..., 2] > 60)).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 40:
        return None
    return float(cent[i, 0]), float(cent[i, 1]), int(stats[i, cv2.CC_STAT_AREA])


def backproject(u: float, v: float, K: np.ndarray, cam_pos: np.ndarray, cam_mat: np.ndarray, z: float) -> np.ndarray:
    """Pixel -> world point on the plane height z (MuJoCo camera: x right, y up, looking along -z)."""
    d_cam = np.array([(u - K[0, 2]) / K[0, 0], -(v - K[1, 2]) / K[1, 1], -1.0])
    d = cam_mat @ d_cam
    t = (z - cam_pos[2]) / d[2]
    return cam_pos + t * d


class CubeRefiner:
    """Removes the side-face bias of the blob centroid: the overhead camera also sees the cube's sides,
    so the centroid sits toward the camera. Finds the cube position whose sim render (cube only, arm
    folded away, same camera and K) has its blob centroid at the observed pixel."""

    def __init__(self, w, K: np.ndarray):
        self.w, self.K = w, K
        m = w.model
        self.cam = m.camera("overhead").id
        self.r = mujoco.Renderer(m, 480, 640)
        self.r.enable_segmentation_rendering()
        # a camera rendered at 640x480 with the scene's fovy matches K's fy; check the principal point
        self.folded = np.array([0.0, -1.6, 1.6, 1.2, 0.0, 0.0])

    def centroid(self, xy: np.ndarray) -> np.ndarray | None:
        w, m, d = self.w, self.w.model, self.w.data
        w.reset(np.clip(self.folded, w.lo, w.hi))
        a = w.cube_qadr
        d.qpos[a: a + 3] = (xy[0], xy[1], 0.015)
        d.qpos[a + 3: a + 7] = (1, 0, 0, 0)
        mujoco.mj_forward(m, d)
        self.r.update_scene(d, camera="overhead")
        seg = self.r.render()
        mask = (seg[..., 0] == w.cube_geom) & (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
        if mask.sum() < 20:
            return None
        v, u = np.nonzero(mask)
        return np.array([u.mean(), v.mean()])

    def refine(self, px: np.ndarray, xy0: np.ndarray, cam_pos, cam_mat, iters: int = 4) -> np.ndarray:
        xy = xy0.copy()
        for _ in range(iters):
            c = self.centroid(xy)
            if c is None:
                return xy0
            # move the cube by the back-projected pixel error
            target = backproject(*px, self.K, cam_pos, cam_mat, CUBE_TOP_Z)[:2]
            now = backproject(*c, self.K, cam_pos, cam_mat, CUBE_TOP_Z)[:2]
            xy = xy + (target - now)
            if np.linalg.norm(target - now) < 2e-4:
                break
        return xy


def grasp_frame(grip: np.ndarray) -> int | None:
    """Index where the jaws have just closed on the cube: after the widest opening in the first 70%
    of the episode, the first frame within 15% of the post-opening minimum's range, plus 10 frames."""
    n = len(grip)
    i_open = int(np.argmax(grip[: int(0.7 * n)]))
    tail = grip[i_open: i_open + 300]
    if len(tail) < 20 or grip[i_open] - tail.min() < 10:
        return None
    lo, hi = tail.min(), grip[i_open]
    k = int(np.argmax(tail < lo + 0.15 * (hi - lo)))
    return min(n - 1, i_open + k + 10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True, help="overhead video file (chunk file index 0)")
    parser.add_argument("--video-file-index", type=int, default=0)
    parser.add_argument("--name", default="real-pickplace-1")
    parser.add_argument("--no-refine", action="store_true", help="skip the side-face correction of the cube position")
    args = parser.parse_args()

    import run_real
    from envs import So101World, prepare_mounted

    prepare_mounted(rebuild=True)
    w = So101World()
    m, d = w.model, w.data
    cid = m.camera("overhead").id
    mujoco.mj_forward(m, d)
    cam_pos, cam_mat = d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3).copy()
    cal = json.loads((CAL / "overhead_intrinsics.json").read_text())
    K, D = np.asarray(cal["camera_matrix"], float), np.asarray(cal["distortion"], float)
    offsets = np.asarray(run_real.load_sim_offsets(), float)
    refiner = None if args.no_refine else CubeRefiner(w, K)

    data = pd.read_parquet(args.data)
    eps = pd.read_parquet(args.episodes)
    vcol = "videos/observation.images.overhead/"
    cap = cv2.VideoCapture(str(args.video))
    rows = []
    for _, e in eps.iterrows():
        if int(e[vcol + "file_index"]) != args.video_file_index:
            continue
        ep = int(e["episode_index"])
        states = np.stack(data[data.episode_index == ep]["observation.state"].to_numpy()).astype(float)
        g = grasp_frame(states[:, 5])
        if g is None:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(float(e[vcol + "from_timestamp"]) * 30)))
        ok, bgr = cap.read()
        if not ok:
            continue
        und = cv2.undistort(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K, D, None, K)
        blob = red_blob(und)
        if blob is None:
            continue
        cube = backproject(blob[0], blob[1], K, cam_pos, cam_mat, CUBE_TOP_Z)
        if refiner is not None:
            cube = np.r_[refiner.refine(np.array(blob[:2]), cube[:2], cam_pos, cam_mat), CUBE_TOP_Z]
        q = w.deg_to_ctrl(states[g] + offsets)
        ee = w.fk(q)
        rows.append({"episode": ep, "grasp_frame": g, "cube_px": blob[:2], "real_cube_xy": cube[:2].tolist(),
                     "sim_gripper_xyz": ee.tolist(), "error_xy_mm": ((ee[:2] - cube[:2]) * 1000).tolist(),
                     "pan_deg_sim": float(states[g, 0] + offsets[0]), "joints_real_deg": states[g].tolist()})
    out = HERE / "outputs" / "real_alignment"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps({"camera": "overhead refit", "offsets_deg": offsets.tolist(),
                                                       "rows": rows}, indent=2))
    err = np.array([r["error_xy_mm"] for r in rows])
    cy = np.array([r["real_cube_xy"][1] for r in rows])
    cx = np.array([r["real_cube_xy"][0] for r in rows])
    pan = np.array([r["pan_deg_sim"] for r in rows])
    print(f"{len(rows)} episodes; sim gripper minus real cube (mm): x {err[:, 0].mean():+.1f} +- {err[:, 0].std():.1f}, "
          f"y {err[:, 1].mean():+.1f} +- {err[:, 1].std():.1f}; |error| median {np.median(np.linalg.norm(err, axis=1)):.1f}")
    for name, v in (("cube y (+ = robot's left)", cy), ("cube x (+ = far)", cx), ("pan (sim deg)", pan)):
        for k, axis in ((0, "x"), (1, "y")):
            slope, icpt = np.polyfit(v, err[:, k], 1)
            r = np.corrcoef(v, err[:, k])[0, 1]
            print(f"  error {axis} vs {name}: slope {slope:+.3f} per unit, r = {r:+.2f}")
    # lateral error perpendicular to the arm's reach direction (what a pan error would produce)
    base = w.base_pos[:2]
    perp = []
    for r in rows:
        c = np.asarray(r["real_cube_xy"]) - base
        t = np.array([-c[1], c[0]]) / np.linalg.norm(c)  # +: counter-clockwise (toward +y for a forward reach)
        perp.append(float(np.asarray(r["error_xy_mm"]) @ t))
    perp = np.array(perp)
    s, i0 = np.polyfit(pan, perp, 1)
    print(f"  sideways error (along the pan direction) vs pan: {s:+.2f} mm/deg, intercept {i0:+.1f} mm, "
          f"r = {np.corrcoef(pan, perp)[0, 1]:+.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    sc = axs[0].scatter(cy * 100, cx * 100, c=np.linalg.norm(err, axis=1), cmap="viridis")
    axs[0].quiver(cy * 100, cx * 100, err[:, 1] / 10, err[:, 0] / 10, angles="xy", scale_units="xy", scale=1, width=0.004)
    axs[0].set_xlabel("real cube y (cm, + = robot's left)")
    axs[0].set_ylabel("real cube x (cm, + = far)")
    axs[0].invert_xaxis()
    axs[0].set_title("sim gripper - real cube at grasp (arrows, true scale)")
    fig.colorbar(sc, ax=axs[0], label="|error| (mm)")
    axs[1].scatter(pan, perp)
    xs = np.linspace(pan.min(), pan.max(), 10)
    axs[1].plot(xs, s * xs + i0, "r-")
    axs[1].set_xlabel("shoulder pan at grasp (sim deg)")
    axs[1].set_ylabel("sideways error (mm, along pan direction)")
    axs[1].set_title(f"{s:+.2f} mm/deg, r = {np.corrcoef(pan, perp)[0, 1]:+.2f}")
    fig.tight_layout()
    fig.savefig(out / f"{args.name}.png", dpi=120)
    print("->", out / f"{args.name}.json")


if __name__ == "__main__":
    main()
