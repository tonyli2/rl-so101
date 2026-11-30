"""Paired real/sim policy check near the grasp: same joints, same cube pose, real vs sim images.

build: for each real run log, take the frame ~0.2 s before the first close, fit the sim cube
(x, y, yaw on the table) so the sim wrist view's red mask matches the real one, and save the
real policy inputs, joints and fitted cube pose as a case file.

eval: for a policy bundle, render the sim inputs for every case and compare the policy's pan
action on real images, sim images and the two hybrids. A policy that sees the real scene as the
sim one gives the same (negative = turn toward the robot's left) pan on both.

    python paired_real_sim.py build outputs/real_runs/pan_0p9/2026* ... --out outputs/paired/cases.npz
    python paired_real_sim.py eval outputs/paired/cases.npz outputs/deploy/ft_real_v5_recentre_s1_400k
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

import deploy
from envs import So101PickPlaceEnv

FRAMES_BEFORE_CLOSE = 6  # policy steps (30 Hz) before the gripper first drops below 20


def red(img):
    hsv = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2HSV)
    return ((hsv[..., 0] < 8) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 100) & (hsv[..., 2] > 50)


class Sim:
    def __init__(self, bundle: Path):
        self.policy = deploy.load_policy(bundle, device="cpu")
        self.env = So101PickPlaceEnv(**self.policy.env_kwargs())
        self.env.reset(seed=0)
        w = self.w = self.env.world
        m = w.model
        self.qa = int(m.jnt_qposadr[m.body_jntadr[m.body("red_cube").id]])
        self.z0 = float(w.data.qpos[self.qa + 2])
        self.site = m.site("gripperframe").id

    def set_state(self, deg, cube_xy_yaw):
        w, d = self.w, self.w.data
        w.reset(w.deg_to_ctrl(np.asarray(deg, float)))
        x, y, yaw = cube_xy_yaw
        d.qpos[self.qa:self.qa + 3] = (x, y, self.z0)
        d.qpos[self.qa + 3:self.qa + 7] = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        mujoco.mj_forward(w.model, d)

    def obs(self):
        o = self.env._observe(fresh=True)
        return {"state": self.env._state_vector().astype(np.float32), "front": o["front"], "wrist": o["wrist"]}

    def jaw_mid(self, deg):
        self.w.reset(self.w.deg_to_ctrl(np.asarray(deg, float)))
        return self.w.data.site_xpos[self.site][:2].copy()

    def pan(self, obs) -> float:
        a, _ = self.policy.model.predict(obs, deterministic=True)
        return float(a[0])


def build(args) -> None:
    from scipy.optimize import minimize

    sim = Sim(args.bundle)
    cases = []
    for run in args.runs:
        log = np.load(run / "log.npz")
        g = log["deg"][:, 5]
        closes = [i for i in range(1, len(g)) if g[i] < 20 <= g[i - 1]]
        if not closes:
            print(f"{run}: no close, skipped")
            continue
        j = closes[0] - FRAMES_BEFORE_CLOSE
        deg, rw = log["deg"][j], log["wrist"][j]
        rm = red(rw)
        if rm.sum() < 100 or rm[:, 0].any() or rm[:, -1].any():
            print(f"{run}: cube not fully in the wrist view, skipped")
            continue
        mid = sim.jaw_mid(deg)

        def pose(c):
            return mid[0] + c[0] / 1000, mid[1] + c[1] / 1000, np.deg2rad(c[2])

        def cost(c):
            sim.set_state(deg, pose(c))
            sm = red(sim.obs()["wrist"])
            return 1 - (sm & rm).sum() / max((sm | rm).sum(), 1)

        best = min((minimize(cost, np.array([dx, dy, yaw]), method="Powell",
                             options={"xtol": 0.1, "ftol": 1e-3, "maxfev": 400})
                    for dx in (-10, 10) for dy in (-10, 10) for yaw in (0, 30)), key=lambda r: r.fun)
        cube = pose(best.x)
        cases.append({"run": str(run), "step": int(j), "deg_sim": deg, "front": log["front"][j], "wrist": rw,
                      "cube_xy_yaw": np.array(cube), "wrist_iou": 1 - best.fun,
                      "cube_from_jaw_mid_mm": best.x[:2]})
        print(f"{run}: step {j}, wrist mask IoU {1 - best.fun:.2f}, cube {best.x[0]:+.0f} mm x / "
              f"{best.x[1]:+.0f} mm y (world) from the jaw midpoint", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **{k: np.array([c[k] for c in cases]) for k in cases[0]})
    print(f"{len(cases)} cases -> {args.out}")


def evaluate(args) -> None:
    sim = Sim(args.bundle)
    c = np.load(args.cases)
    rows = []
    for i in range(len(c["run"])):
        sim.set_state(c["deg_sim"][i], c["cube_xy_yaw"][i])
        S = sim.obs()
        R = {"state": S["state"], "front": c["front"][i], "wrist": c["wrist"][i]}
        r = [sim.pan(R), sim.pan(S), sim.pan({**R, "front": S["front"]}), sim.pan({**R, "wrist": S["wrist"]})]
        rows.append(r)
        print(f"{Path(str(c['run'][i])).name}: cube {c['cube_from_jaw_mid_mm'][i][1]:+.0f} mm y | pan real {r[0]:+.2f}  "
              f"sim {r[1]:+.2f}  real-wrist+sim-front {r[2]:+.2f}  sim-wrist+real-front {r[3]:+.2f}")
    m = np.mean(rows, axis=0)
    print(f"\nmean pan action ({len(rows)} cases): real {m[0]:+.2f}  sim {m[1]:+.2f}  "
          f"real-wrist+sim-front {m[2]:+.2f}  sim-wrist+real-front {m[3]:+.2f}")
    if args.json:
        args.json.write_text(json.dumps({"bundle": str(args.bundle), "cases": str(args.cases), "pan": rows,
                                         "mean": m.tolist()}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("runs", nargs="+", type=Path)
    b.add_argument("--bundle", type=Path, default=Path("outputs/deploy/ft_real_v5_recentre_s1_400k"),
                   help="any bundle; only its env settings (scene, image size) are used")
    b.add_argument("--out", type=Path, default=Path("outputs/paired/cases.npz"))
    e = sub.add_parser("eval")
    e.add_argument("cases", type=Path)
    e.add_argument("bundle", type=Path)
    e.add_argument("--json", type=Path)
    args = parser.parse_args()
    build(args) if args.cmd == "build" else evaluate(args)


if __name__ == "__main__":
    main()
