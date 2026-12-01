"""Paired real/sim policy check near the grasp: same joints, same cube pose, real vs sim images.

build: for each real run log, take the frame ~0.2 s before the first close, fit the sim cube
(x, y, yaw on the table) so the sim wrist view's red mask matches the real one, and save the
real policy inputs, joints and fitted cube pose as a case file.

eval: for a policy bundle, render the sim inputs for every case and compare the policy's pan
action on real images, sim images and the two hybrids. A policy that sees the real scene as the
sim one gives the same (negative = turn toward the robot's left) pan on both.

descent: the same comparison over the whole descent, not just the case frame: every frame from
--from-height above the table down to the case frame, with the full action expressed as gripper
motion (radial = away from the base, lateral = toward the robot's left, z) plus the gripper
command. The cube is assumed still at its fitted pose, which holds until the jaws touch it; the
real/sim wrist cube IoU is reported per height band so misaligned views are visible.

    python paired_real_sim.py build outputs/real_runs/pan_0p9/2026* ... --out outputs/paired/cases.npz
    python paired_real_sim.py eval outputs/paired/cases.npz outputs/deploy/ft_real_v5_recentre_s1_400k
    python paired_real_sim.py descent outputs/paired/cases.npz <runs dir> outputs/deploy/A outputs/deploy/B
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

    def tip(self, deg):
        """gripperframe position and the shoulder (pan axis) xy at these joints."""
        self.w.reset(self.w.deg_to_ctrl(np.asarray(deg, float)))
        d = self.w.data
        return d.site_xpos[self.site].copy(), d.xpos[self.w.model.body("shoulder").id][:2].copy()

    def motion(self, deg, action, scale_deg) -> np.ndarray:
        """Gripper motion (mm) for a relative action from these joints: radial, lateral (+ = left), z."""
        p0, base = self.tip(deg)
        q = np.asarray(deg, float).copy()
        q[:5] += np.asarray(action[:5]) * scale_deg[:5]
        p1, _ = self.tip(q)
        r = (p0[:2] - base) / np.linalg.norm(p0[:2] - base)
        dp = (p1 - p0) * 1000
        return np.array([dp[:2] @ r, dp[:2] @ np.array([-r[1], r[0]]), dp[2]])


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


def descent(args) -> None:
    sim = Sim(args.bundles[0])
    pols = {Path(b).name: (sim.policy if k == 0 else deploy.load_policy(b, device="cpu")) for k, b in enumerate(args.bundles)}
    c = np.load(args.cases)
    dirs = {p.name.split("__")[-1]: p for p in args.runs_dir.iterdir() if (p / "log.npz").is_file()}
    table_z = sim.z0 - 0.015  # the cube is a 3 cm cube resting on the table
    bands = np.array(args.bands) / 1000
    rows = []
    for i, run in enumerate(c["run"]):
        name = str(run).replace("\\", "/").rstrip("/").split("/")[-1].split("__")[-1]
        if name not in dirs:
            print(f"case {i}: run {name} not found, skipped")
            continue
        log = np.load(dirs[name] / "log.npz")
        last = int(c["step"][i])
        heights = np.array([sim.tip(q)[0][2] - table_z for q in log["deg"][: last + 1]])
        above = np.nonzero(heights > args.from_height)[0]
        first = int(above[-1]) + 1 if len(above) else 0  # start of the final descent below --from-height
        for j in range(first, last + 1):
            deg = log["deg"][j]
            sim.set_state(deg, c["cube_xy_yaw"][i])
            S = sim.obs()
            R = {"state": S["state"], "front": log["front"][j], "wrist": log["wrist"][j]}
            rm, sm = red(R["wrist"]), red(S["wrist"])
            iou = float((rm & sm).sum() / max((rm | sm).sum(), 1)) if (rm.sum() > 30 or sm.sum() > 30) else np.nan
            row = {"case": i, "frame": j, "height_mm": heights[j] * 1000, "iou": iou}
            for n, pol in pols.items():
                scale = np.rad2deg(np.asarray(pol.obs["relative_scale"], float))
                for src, obs in (("real", R), ("sim", S)):
                    a, _ = pol.model.predict(obs, deterministic=True)
                    row[f"{n}|{src}"] = np.r_[sim.motion(deg, a, scale), a[5]].tolist()
            rows.append(row)
        print(f"case {i:2d} {name}: frames {first}..{last} ({heights[first] * 1000:.0f} -> {heights[last] * 1000:.0f} mm)",
              flush=True)

    h = np.array([r["height_mm"] for r in rows]) / 1000
    iou = np.array([r["iou"] for r in rows])
    which = np.digitize(h, bands)
    labels = [f"<{bands[0] * 1000:.0f}"] + [f"{lo * 1000:.0f}-{hi * 1000:.0f}" for lo, hi in zip(bands[:-1], bands[1:])] + [f">{bands[-1] * 1000:.0f}"]
    print("\nper-step gripper motion (mm; radial + = away from the base, lateral + = toward the robot's left) and "
          "gripper command (+ = open), real images vs sim images at the same joints and cube pose")
    summary = {}
    for n in pols:
        real = np.array([r[f"{n}|real"] for r in rows])
        simv = np.array([r[f"{n}|sim"] for r in rows])
        print(f"\n{n}\n{'height (mm)':>12s} {'n':>4s} {'IoU':>5s} | {'radial r/s':>13s} {'lateral r/s':>13s} "
              f"{'z r/s':>13s} {'grip r/s':>13s} | {'mean |real-sim|: rad lat z grip':>32s}")
        summary[n] = {}
        for b, lab in enumerate(labels):
            k = which == b
            if not k.any():
                continue
            mr, ms, md = real[k].mean(0), simv[k].mean(0), np.abs(real[k] - simv[k]).mean(0)
            print(f"{lab:>12s} {k.sum():4d} {np.nanmedian(iou[k]) if np.isfinite(iou[k]).any() else np.nan:5.2f} | "
                  + " ".join(f"{a:+6.2f}/{s:+6.2f}" for a, s in zip(mr, ms))
                  + f" | {md[0]:7.2f} {md[1]:6.2f} {md[2]:6.2f} {md[3]:6.2f}")
            summary[n][lab] = {"n": int(k.sum()), "real": mr.tolist(), "sim": ms.tolist(), "abs_diff": md.tolist()}
    if args.json:
        args.json.write_text(json.dumps({"bundles": [str(b) for b in args.bundles], "cases": str(args.cases),
                                         "bands_mm": args.bands, "summary": summary, "frames": rows}, indent=1))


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
    s = sub.add_parser("descent")
    s.add_argument("cases", type=Path)
    s.add_argument("runs_dir", type=Path, help="folder with one sub-folder (log.npz) per run")
    s.add_argument("bundles", nargs="+", type=Path)
    s.add_argument("--from-height", type=float, default=0.10, help="metres above the table where the descent starts")
    s.add_argument("--bands", type=float, nargs="+", default=[20, 40, 60, 80], help="height band edges, mm")
    s.add_argument("--json", type=Path)
    args = parser.parse_args()
    {"build": build, "eval": evaluate, "descent": descent}[args.cmd](args)


if __name__ == "__main__":
    main()
