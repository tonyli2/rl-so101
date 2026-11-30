"""Why does a policy fail in the weak cube positions? Per-episode failure labels, videos, and an
IK-expert feasibility check in the same cells.

For each policy and grid cell, runs N episodes (training-style randomization by default, as in
``grid_eval.py --randomize``) and labels every episode from a per-step trace:

* ``success``;
* lifted, then failed: ``dropped`` (cube back on the table outside the bin), ``missed_bin``
  (lifted, never inside the bin), ``not_released`` (in the bin, still held at the deadline);
* never lifted: ``no_approach`` (gripper never within 2 cm of the cube in xy), ``never_closed``,
  ``closed_high`` (first close with the gripper site > 2 cm above grasp height), ``closed_off_centre``
  (first close > 1.2 cm from the cube in xy), ``pushed`` (cube moved > 1.5 cm before the first close),
  ``slipped`` (closed in place but the cube never left the table).

The scripted IK expert (make_scripted_dataset.Expert, which knows the true cube position) runs in the
same cells, nominal and under the actuator + calibration factors (delay, servo gains, deadband and
joint-reading error), to separate "the policy can't" from "the arm can't".

    python diagnose_grasps.py --policies outputs/ppo/ft_real_v3_s1/model_800000.zip outputs/ppo/ft_real_v3_s1/model_0.zip
Writes outputs/diag_grasp/<name>/{episodes.jsonl, summary.md, videos/*.mp4}.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "cgl" if sys.platform == "darwin" else "wgl")

import numpy as np

HERE = Path(__file__).resolve().parent
# grid_eval's 3x3 grid: row 0 = +x (far), col 0 = +y (robot's left); offsets in metres.
CELLS = {"far_left": (0.04, 0.04), "far_centre": (0.04, 0.0), "far_right": (0.04, -0.04),
         "near_left": (-0.04, 0.04), "near_centre": (-0.04, 0.0), "near_right": (-0.04, -0.04),
         "centre": (0.0, 0.0)}
GRASP_Z = 0.012  # gripper-site height of a good grasp (make_scripted_dataset)


def label(trace: dict, success: bool) -> str:
    if success:
        return "success"
    if trace["lifted"]:
        if trace["in_box_ever"]:
            return "not_released"
        return "dropped" if trace["dropped"] else "missed_bin"
    if trace["min_xy"] > 0.02:
        return "no_approach"
    c = trace["first_close"]
    if c is None:
        return "never_closed"
    if trace["push_before_close"] > 0.015:
        return "pushed"
    if c["z"] - GRASP_Z > 0.02:
        return "closed_high"
    if c["xy"] > 0.012:
        return "closed_off_centre"
    return "slipped"


def episode(env, act, video: list | None) -> tuple[bool, dict]:
    """Runs one episode with ``act(obs, env) -> action``; returns (success, trace)."""
    from envs import CUBE_HALF, GRIPPER

    w = env.world
    obs = env._last_obs
    cube0 = w.cube_pos()
    tr = {"lifted": False, "in_box_ever": False, "dropped": False, "min_xy": np.inf, "first_close": None,
          "closes": 0, "push_before_close": 0.0, "steps": 0}
    grip_prev = None
    success = False
    for t in range(env.episode_steps):
        if video is not None and t % 2 == 0:
            video.append(np.concatenate([w.render(env.camera, 180, 240), w.render(env.WRIST_CAMERA, 180, 240)], 1))
        obs, _, term, trunc, info = env.step(act(obs, env))
        ee, cube = w.ee_pos(), w.cube_pos()
        xy = float(np.linalg.norm(ee[:2] - cube[:2]))
        tr["min_xy"] = min(tr["min_xy"], xy)
        grip = float(w.ctrl_to_deg(env._held)[GRIPPER])  # applied gripper command, 0 closed .. 100 open
        if grip_prev is not None and grip_prev >= 30 > grip:
            tr["closes"] += 1
            if tr["first_close"] is None:
                tr["first_close"] = {"t": t, "xy": xy, "z": float(ee[2]), "cube_z": float(cube[2])}
        grip_prev = grip
        if tr["first_close"] is None:
            tr["push_before_close"] = max(tr["push_before_close"], float(np.linalg.norm(cube[:2] - cube0[:2])))
        if info["cube_lifted"]:
            tr["lifted"] = True
        if info["cube_in_box"]:
            tr["in_box_ever"] = True
        if tr["lifted"] and cube[2] < CUBE_HALF + 0.005 and not info["cube_in_box"]:
            tr["dropped"] = True
        tr["steps"] = t + 1
        if term or trunc:
            success = bool(info["is_success"])
            break
    tr["min_xy"] = float(tr["min_xy"])
    return success, tr


def work(job: dict) -> list[dict]:
    import cv2
    import torch

    import deploy
    from envs import So101PickPlaceEnv

    torch.set_num_threads(1)
    rnd = {"factors": job["factors"], "ranges": job["ranges"]} if job["factors"] else None
    if job["kind"] == "policy":
        policy = deploy.load_policy(job["policy"], device="cpu")
        env = So101PickPlaceEnv(**policy.env_kwargs(**({"randomize": rnd} if rnd else {})))
        act = lambda obs, env: policy.model.predict(obs, deterministic=True)[0]  # noqa: E731
    else:  # scripted expert: absolute joint targets from the true cube position
        import make_scripted_dataset as S

        deploy.load_policy(job["policy"], device="cpu").env_kwargs()  # configure train_bc (layout ranges)
        import train_bc

        kw = train_bc.env_kwargs(**({"randomize": rnd} if rnd else {}))
        kw.update(action_mode="absolute", image=False, wrist=False)
        kw.pop("relative_scale", None), kw.pop("relative_base", None), kw.pop("resync", None)
        env = So101PickPlaceEnv(**kw)
        holder = {}

        def act(obs, env):
            out = holder["expert"].step()
            q = env.world.qpos if out is None else out[1]
            return S.to_action(env.world, q)
    env.reset(seed=0)
    cube0, box0 = env.world.cube_start[:2].copy(), env._box0[:2].copy()
    rows = []
    for k in range(job["episodes"]):
        xy = cube0 + np.asarray(job["offset"])
        obs, _ = env.reset(seed=job["seed"] + k, options={"layout": {"cube_xy": xy, "bin_xy": box0}})
        env._last_obs = obs
        if job["kind"] == "expert":
            holder["expert"] = S.Expert(env, np.random.default_rng(job["seed"] + k), 0.0)
        frames = [] if job["kind"] == "policy" else None
        try:
            success, tr = episode(env, act, frames)
        except RuntimeError as e:  # expert IK failure
            success, tr = False, {"error": str(e), "lifted": False, "in_box_ever": False, "dropped": False,
                                  "min_xy": np.inf, "first_close": None, "push_before_close": 0.0}
        lab = label(tr, success) if "error" not in tr else "ik_failed"
        cal = env.last_factors.get("calibration", {}).get("joint_bias_deg")
        row = {"kind": job["kind"], "policy": job["policy"] if job["kind"] == "policy" else "expert",
               "setting": job["setting"], "cell": job["cell"], "episode": k, "label": lab,
               "joint_bias_deg": cal, "trace": tr}
        if frames is not None and lab != "success" and k < job["videos"]:
            vid = Path(job["out"]) / "videos" / f"{Path(job['policy']).stem}_{job['cell']}_{k}_{lab}.mp4"
            vid.parent.mkdir(parents=True, exist_ok=True)
            h, wd = frames[0].shape[:2]
            vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 15, (wd, h))
            for f in frames:
                vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            vw.release()
            row["video"] = str(vid.relative_to(job["out"]))
        rows.append(row)
    env.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policies", nargs="+", type=Path, required=True)
    parser.add_argument("--cells", nargs="+", default=["near_left", "near_centre", "far_left", "far_right", "centre"],
                        choices=list(CELLS))
    parser.add_argument("--episodes", type=int, default=12, help="per policy and cell")
    parser.add_argument("--videos", type=int, default=2, help="failure videos per policy and cell (first N episodes)")
    parser.add_argument("--randomize", nargs="*", default=["appearance", "camera", "friction", "actuator", "calibration"])
    parser.add_argument("--randomize-ranges", type=Path, default=HERE / "randomization_ranges_v3_real.json")
    parser.add_argument("--no-expert", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--name", default="v3")
    args = parser.parse_args()

    import envs
    envs.prepare_mounted(rebuild=True)
    out = HERE / "outputs" / "diag_grasp" / args.name
    out.mkdir(parents=True, exist_ok=True)
    ranges = json.loads(args.randomize_ranges.read_text())["ranges"]
    jobs = []
    for i, cell in enumerate(args.cells):
        base = {"cell": cell, "offset": list(CELLS[cell]), "episodes": args.episodes, "seed": 7000 + 100 * i,
                "ranges": ranges, "out": str(out), "videos": args.videos}
        for p in args.policies:
            jobs.append({**base, "kind": "policy", "policy": str(p), "factors": args.randomize, "setting": "randomized"})
        if not args.no_expert:  # the expert sees no images: only the physical factors matter
            for setting, factors in (("nominal", []), ("actuator+calibration", ["actuator", "calibration"])):
                jobs.append({**base, "kind": "expert", "policy": str(args.policies[0]), "factors": factors,
                             "setting": setting})
    start = time.time()
    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        rows = [r for batch in pool.imap_unordered(work, jobs) for r in batch]
    with open(out / "episodes.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")

    labels = ["success", "dropped", "missed_bin", "not_released", "no_approach", "never_closed", "pushed",
              "closed_high", "closed_off_centre", "slipped", "ik_failed"]
    lines = [f"# Grasp diagnosis ({args.name})", "", f"Settings: policy episodes under {args.randomize} "
             f"({args.randomize_ranges.name}); expert nominal and under actuator+calibration. "
             f"{args.episodes} episodes per cell.", ""]
    groups = sorted({(r["policy"], r["setting"]) for r in rows})
    for pol, setting in groups:
        lines += [f"## {Path(pol).stem if pol != 'expert' else 'IK expert'} ({setting})", "",
                  "| cell | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
        for cell in args.cells:
            sel = [r for r in rows if r["policy"] == pol and r["setting"] == setting and r["cell"] == cell]
            lines.append(f"| {cell} | " + " | ".join(str(sum(r["label"] == lab for r in sel)) for lab in labels) + " |")
        closes = [r["trace"]["first_close"] for r in rows if r["policy"] == pol and r["setting"] == setting
                  and r["trace"].get("first_close")]
        if closes:
            z = np.array([c["z"] - GRASP_Z for c in closes]) * 100
            xy = np.array([c["xy"] for c in closes]) * 100
            lines += ["", f"First close: height above grasp {np.median(z):.1f} cm median "
                      f"({np.percentile(z, 90):.1f} p90), xy offset {np.median(xy):.1f} cm median "
                      f"({np.percentile(xy, 90):.1f} p90), n={len(closes)}.", ""]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n{len(jobs)} jobs in {time.time() - start:.0f} s -> {out}")


if __name__ == "__main__":
    main()
