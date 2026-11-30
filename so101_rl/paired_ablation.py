"""Which image difference makes real frames read as "centred"? Ablations on the paired real/sim cases.

For each case of paired_real_sim.py (same joints, fitted cube pose) the policy's pan action is
computed with one image property changed at a time, in both directions:
  sim -> real-like: soft light / shadows off (re-rendered), exposure, cube colour, blur + noise;
  real -> sim-like: brightness stretched so the table is white, cube recoloured to the sim red.
A change that removes the correction from the sim images (pan -> ~ +0.08, the real value) or
restores it on the real images (pan -> ~ -0.20) points at the property the policy relies on.
Pan: + = toward the robot's right; the cubes sit 4-18 mm toward the robot's left.

    python paired_ablation.py outputs/paired/v5_cases.npz outputs/deploy/ft_real_v5_recentre_s1_400k
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import randomization
from paired_real_sim import Sim, red


def exposure(img: np.ndarray, k: float) -> np.ndarray:
    return np.clip(img.astype(np.float32) * k, 0, 255).astype(np.uint8)


def blur_noise(img: np.ndarray, sigma_px: float = 0.6, noise: float = 3.0, seed: int = 0) -> np.ndarray:
    out = cv2.GaussianBlur(img, (0, 0), sigma_px).astype(np.float32)
    out += np.random.default_rng(seed).normal(0, noise, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def recolour_cube(img: np.ndarray, rgb) -> np.ndarray:
    out = img.copy()
    out[red(img)] = np.asarray(rgb, np.uint8)
    return out


def white_table(img: np.ndarray) -> np.ndarray:
    """Scale brightness so the bright (non-cube, non-dark) pixels' median becomes 255."""
    lum = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    bg = lum[(~red(img)) & (lum > 60)]
    k = 255.0 / max(1.0, float(np.median(bg))) if bg.size else 1.0
    return exposure(img, k)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    sim = Sim(args.bundle)
    rz = randomization.Randomizer(sim.w)
    c = np.load(args.cases)
    n = len(c["run"])

    def render(case: int, light: dict | None = None) -> dict:
        if light:
            rz.apply({"soft_light": light})
        sim.set_state(c["deg_sim"][case], c["cube_xy_yaw"][case])
        o = sim.obs()
        rz.nominal()
        return o

    # median cube colours (real and sim) over all cases, for the recolouring ablations
    real_rgb = np.median(np.concatenate([c["wrist"][i][red(c["wrist"][i])] for i in range(n)]), axis=0)
    sim_rgb = np.median(np.concatenate([render(i)["wrist"][red(render(i)["wrist"])] for i in range(n)]), axis=0)
    print(f"median cube RGB in the wrist view: real {real_rgb.astype(int)}, sim {sim_rgb.astype(int)}")

    both = lambda f: (lambda o: {**o, "front": f(o["front"]), "wrist": f(o["wrist"])})  # noqa: E731
    wrist = lambda f: (lambda o: {**o, "wrist": f(o["wrist"])})  # noqa: E731
    sim_tests = {
        "sim (baseline)": (None, lambda o: o),
        "sim, soft light 0.8 (no hard shadow)": ({"softness": 0.8}, lambda o: o),
        "sim, shadows off": ({"shadows_off": True}, lambda o: o),
        "sim, exposure x0.6 (table grey as real)": (None, both(lambda x: exposure(x, 0.6))),
        "sim, cube recoloured to real": (None, both(lambda x: recolour_cube(x, real_rgb))),
        "sim, blur + noise": (None, both(blur_noise)),
        "sim, wrist only: soft 0.8 + x0.6 + real cube + blur": ({"softness": 0.8}, wrist(lambda x: blur_noise(recolour_cube(exposure(x, 0.6), real_rgb)))),
        "sim, all of the above (both cameras)": ({"softness": 0.8}, both(lambda x: blur_noise(recolour_cube(exposure(x, 0.6), real_rgb)))),
    }
    real_tests = {
        "real (baseline)": lambda o: o,
        "real, table stretched to white": both(white_table),
        "real, cube recoloured to sim": both(lambda x: recolour_cube(x, sim_rgb)),
        "real, both": both(lambda x: recolour_cube(white_table(x), sim_rgb)),
        "real, wrist only: both": wrist(lambda x: recolour_cube(white_table(x), sim_rgb)),
    }
    results = {}
    for name, (light, f) in sim_tests.items():
        results[name] = [sim.pan(f(render(i, light))) for i in range(n)]
    for name, f in real_tests.items():
        results[name] = []
        for i in range(n):
            S = render(i)
            R = {"state": S["state"], "front": c["front"][i], "wrist": c["wrist"][i]}
            results[name].append(sim.pan(f(R)))
    print(f"\n{'input images':58s} mean pan   cases turning left (< -0.1)   (sim -0.20 / real +0.08 reference)")
    for name, v in results.items():
        v = np.asarray(v)
        print(f"{name:58s} {v.mean():+.2f}      {(v < -0.1).sum():2d}/{n}")
    if args.json:
        args.json.write_text(json.dumps({"bundle": str(args.bundle), "real_rgb": real_rgb.tolist(), "sim_rgb": sim_rgb.tolist(),
                                         "pan": {k: list(map(float, v)) for k, v in results.items()}}, indent=1))


if __name__ == "__main__":
    main()
