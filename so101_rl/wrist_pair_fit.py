"""Fit the wrist camera's mount pose from a wrist_pair_capture.py session, then check the arm's height.

Stage 1 (camera): the fixed jaw is rigid with the camera and the moving jaw's angle is measured, so
their outlines in the real wrist frames pin the camera's pose on the gripper. Six offsets (position
in the camera frame, small rotations about the camera axes) plus an offset on the gripper reading
(the real moving jaw may open wider than the sim's at the same reading) are fitted to minimise the symmetric
boundary distance between the real and sim jaw masks over all poses.

Stage 2 (cube / arm height): with the fitted camera, each pose's cube is fitted in x, y, z and yaw.
The cube was resting on the table, so its fitted height minus the true one says how far the real
gripper sits above (+) or below (-) where the sim's forward kinematics put it at the measured joints.
Its x/y relative to the jaw midpoint shows how centred the hand placement was.

    python wrist_pair_fit.py outputs/wrist_pair/20261129-155530   # needs scipy
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

if os.uname().sysname == "Darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")

import cv2
import mujoco
import numpy as np
from scipy.optimize import minimize

from envs import So101World, prepare_mounted

H, W = 240, 320


def real_masks(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    cube = (((hsv[..., 0] < 8) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 100) & (hsv[..., 2] > 60)).astype(np.uint8)
    cube = cv2.morphologyEx(cube, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    dark = ((hsv[..., 2] < 70) & (cube == 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    xs = np.arange(W)[None, :]
    fixed = largest(dark * (xs < 0.7 * W))
    moving = largest(dark * (xs >= 0.7 * W))
    return {"fixed": fixed, "moving": moving, "cube": largest(cube)}


def largest(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n <= 1:
        return np.zeros_like(mask, bool)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == k


def boundary_dist(a, b):
    """Symmetric mean distance (px) between the outlines of masks a and b, ignoring the image border."""
    if a.sum() < 20 or b.sum() < 20:
        return 50.0
    inner = np.zeros((H, W), bool)
    inner[2:-2, 2:-2] = True

    def edge(m):
        m8 = m.astype(np.uint8)
        return (m8 - cv2.erode(m8, np.ones((3, 3), np.uint8))).astype(bool) & inner

    ea, eb = edge(a), edge(b)
    da = cv2.distanceTransform((~ea).astype(np.uint8), cv2.DIST_L2, 3)
    db = cv2.distanceTransform((~eb).astype(np.uint8), cv2.DIST_L2, 3)
    return 0.5 * (min(da[eb].mean(), 50) + min(db[ea].mean(), 50))


def rotvec_deg(v):
    q = np.zeros(4)
    ang = np.linalg.norm(v)
    mujoco.mju_axisAngle2Quat(q, np.asarray(v) / ang if ang > 1e-12 else np.array([1.0, 0, 0]), np.deg2rad(ang))
    return q


class Scene:
    def __init__(self):
        prepare_mounted(rebuild=False)
        self.w = So101World()
        m = self.m = self.w.model
        self.d = self.w.data
        self.cam = m.camera("wrist_cam").id
        self.pos0, self.quat0 = m.cam_pos[self.cam].copy(), m.cam_quat[self.cam].copy()
        self.cube = m.body("red_cube").id
        self.qa = int(m.jnt_qposadr[m.body_jntadr[self.cube]])
        self.z0 = float(m.qpos0[self.qa + 2])
        self.fixed_b, self.moving_b = m.body("gripper").id, m.body("moving_jaw_so101_v1").id
        self.r = mujoco.Renderer(m, H, W)
        self.r.enable_segmentation_rendering()
        self.site = m.site("gripperframe").id

    def set_camera(self, x):
        """x = (dx, dy, dz) mm in the camera frame, (rx, ry, rz) deg about the camera axes."""
        R0 = np.zeros(9)
        mujoco.mju_quat2Mat(R0, self.quat0)
        self.m.cam_pos[self.cam] = self.pos0 + R0.reshape(3, 3) @ (np.asarray(x[:3]) / 1000)
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, self.quat0, rotvec_deg(x[3:6]))
        self.m.cam_quat[self.cam] = q

    def pose(self, deg_sim, cube=None):
        self.w.reset(self.w.deg_to_ctrl(deg_sim))
        d = self.d
        if cube is None:  # out of view
            d.qpos[self.qa:self.qa + 3] = (0.6, 0.6, self.z0)
        else:
            x, y, z, yaw = cube
            d.qpos[self.qa:self.qa + 3] = (x, y, z)
            d.qpos[self.qa + 3:self.qa + 7] = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        mujoco.mj_forward(self.m, d)

    def masks(self):
        self.r.update_scene(self.d, camera="wrist_cam", scene_option=self.w._scene_option)
        seg = self.r.render()
        objid, objtype = seg[..., 0], seg[..., 1]
        body = np.full((H, W), -1)
        g = objtype == int(mujoco.mjtObj.mjOBJ_GEOM)
        body[g] = self.m.geom_bodyid[objid[g]]
        return {"fixed": body == self.fixed_b, "moving": body == self.moving_b, "cube": body == self.cube}

    def jaw_frame(self):
        """Jaw midpoint (gripperframe site) xy and the jaw-closing direction's yaw."""
        R = self.d.site_xmat[self.site].reshape(3, 3)
        return self.d.site_xpos[self.site].copy(), R


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()

    cap = json.loads((args.run / "capture.json").read_text())
    poses = cap["poses"]
    real = [real_masks(cv2.resize(cv2.imread(str(args.run / f"{p['tag']}_wrist.png")), (W, H), interpolation=cv2.INTER_AREA))
            for p in poses]
    sc = Scene()

    def grip(p, g):
        q = np.asarray(p["measured_sim"], float).copy()
        q[5] = np.clip(q[5] + g, 0, 100)
        return q

    def jaw_cost(x):
        sc.set_camera(x[:6])
        tot = 0.0
        for p, rm in zip(poses, real):
            sc.pose(grip(p, x[6]))
            sm = sc.masks()
            tot += boundary_dist(sm["fixed"], rm["fixed"]) + 0.5 * boundary_dist(sm["moving"], rm["moving"])
        return tot / len(poses)

    x0 = np.zeros(7)
    c0 = jaw_cost(x0)
    best = None
    for start in (x0, np.array([3, 3, 0, 2, 2, 0, 5.0]), np.array([-3, -3, 0, -2, -2, 0, 10.0])):
        res = minimize(jaw_cost, start, method="Powell", options={"xtol": 1e-2, "ftol": 1e-3, "maxfev": 1500})
        print(f"  start {start} -> cost {res.fun:.2f} px at {np.round(res.x, 2)}", flush=True)
        if best is None or res.fun < best.fun:
            best = res
    xc = best.x
    print(f"\nStage 1, jaw outlines: {c0:.2f} px with the CAD camera -> {best.fun:.2f} px after the fit")
    print(f"  camera offset (camera frame): dx {xc[0]:+.1f} dy {xc[1]:+.1f} dz {xc[2]:+.1f} mm; "
          f"rotation rx {xc[3]:+.2f} ry {xc[4]:+.2f} rz {xc[5]:+.2f} deg; gripper reading offset {xc[6]:+.1f} (0-100 units)")

    out = {"run": str(args.run), "camera_offset": {"pos_mm_camera_frame": xc[:3].tolist(), "rotvec_deg_camera_frame": xc[3:6].tolist(),
                                                        "gripper_offset_units": float(xc[6])},
           "jaw_cost_px": {"cad": c0, "fit": float(best.fun)}, "poses": []}
    rows = []
    for label, xcam in (("CAD camera", x0), ("fitted camera", xc)):
        sc.set_camera(xcam[:6])
        print(f"\nStage 2 with the {label}: per-pose cube fit")
        hz = []
        for p, rm in zip(poses, real):
            sc.pose(grip(p, xcam[6]))
            mid, R = sc.jaw_frame()
            yaw0 = np.arctan2(R[1, 0], R[0, 0])

            def cube_cost(c):
                sc.pose(grip(p, xcam[6]), (mid[0] + c[0] / 1000, mid[1] + c[1] / 1000, sc.z0 + c[2] / 1000, yaw0 + np.deg2rad(c[3])))
                return boundary_dist(sc.masks()["cube"], rm["cube"])

            best_c = None
            for yaw_start in (0.0, 45.0, -45.0, 90.0):
                r2 = minimize(cube_cost, np.array([0, 0, 0, yaw_start]), method="Powell",
                              options={"xtol": 1e-2, "ftol": 1e-3, "maxfev": 800})
                if best_c is None or r2.fun < best_c.fun:
                    best_c = r2
            c = best_c.x
            hz.append(c[2])
            # offsets in the jaw frame: along the gripperframe x/y axes projected on the table
            ex, ey = R[:2, 0] / np.linalg.norm(R[:2, 0]), R[:2, 1] / np.linalg.norm(R[:2, 1])
            print(f"  {p['tag']}: cube fit {best_c.fun:.2f} px; height above table {c[2]:+.1f} mm; "
                  f"offset from jaw midpoint ({c[0]:+.1f}, {c[1]:+.1f}) mm world = "
                  f"({np.dot(c[:2], ex):+.1f} along site x, {np.dot(c[:2], ey):+.1f} along site y)", flush=True)
            if label == "fitted camera":
                out["poses"].append({"tag": p["tag"], "cube_fit_px": float(best_c.fun), "cube_dxyz_mm_yaw_deg": c.tolist()})
                sc.pose(grip(p, xcam[6]), (mid[0] + c[0] / 1000, mid[1] + c[1] / 1000, sc.z0 + c[2] / 1000, yaw0 + np.deg2rad(c[3])))
                sm = sc.masks()
                img = cv2.resize(cv2.imread(str(args.run / f"{p['tag']}_wrist.png")), (W, H))
                for k, col in (("fixed", (255, 255, 0)), ("moving", (255, 0, 255)), ("cube", (0, 255, 0))):
                    e = sm[k].astype(np.uint8) - cv2.erode(sm[k].astype(np.uint8), np.ones((3, 3), np.uint8))
                    img[e.astype(bool)] = col
                rows.append(img)
        print(f"  cube height error: mean {np.mean(hz):+.1f} mm, std {np.std(hz):.1f} mm")
        out[f"cube_height_mm_{label.split()[0].lower()}"] = {"mean": float(np.mean(hz)), "std": float(np.std(hz))}

    rows += [np.zeros_like(rows[0])] * (-len(rows) % 4)
    sheet = np.vstack([np.hstack(rows[i:i + 4]) for i in range(0, len(rows), 4)])
    cv2.imwrite(str(args.run / "fit_overlay.jpg"), sheet)
    (args.run / "fit.json").write_text(json.dumps(out, indent=1, default=float))
    print("\nsaved", args.run / "fit.json", "and fit_overlay.jpg (sim outlines on the real frames)")


if __name__ == "__main__":
    main()
