"""Real/sim image pairs from real policy runs, for the consistency fine-tune (finetune_consistency.py).

For every case of paired_real_sim.py (a real run whose cube pose was fitted so the sim wrist view
matches the real one at the frame 0.2 s before the first close), each policy frame from the start of
the run up to that frame becomes a pair: the real 96x128 inputs and the sim inputs rendered at the
logged joints with the cube at the fitted pose. The cube is still until the jaws reach it, unless the
arm pushed it first, so frames where the cube is visible in both wrist views but the red masks
disagree (IoU < --min-iou) are dropped.

    python build_real_pairs.py outputs/paired/v5_cases.npz <release dir>/runs --out outputs/paired/pairs_v5.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from paired_real_sim import FRAMES_BEFORE_CLOSE, Sim, red


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", type=Path)
    parser.add_argument("runs_dir", type=Path, help="folder with one sub-folder (log.npz) per run")
    parser.add_argument("--bundle", type=Path, default=Path("outputs/deploy/ft_real_v5_recentre_s1_400k"),
                        help="any bundle; only its env settings (scene, image size) are used")
    parser.add_argument("--min-iou", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=Path("outputs/paired/pairs_v5.npz"))
    args = parser.parse_args()

    sim = Sim(args.bundle)
    c = np.load(args.cases)
    dirs = {p.name.split("__")[-1]: p for p in args.runs_dir.iterdir() if (p / "log.npz").is_file()}
    out = {k: [] for k in ("case", "frame", "state", "real_front", "real_wrist", "sim_front", "sim_wrist", "iou")}
    for i, run in enumerate(c["run"]):
        name = str(run).replace("\\", "/").rstrip("/").split("/")[-1].split("__")[-1]
        if name not in dirs:
            print(f"case {i}: run {name} not found, skipped")
            continue
        log = np.load(dirs[name] / "log.npz")
        last = int(c["step"][i])
        kept = dropped = 0
        for j in range(0, last + 1):
            sim.set_state(log["deg"][j], c["cube_xy_yaw"][i])
            S = sim.obs()
            rm, sm = red(log["wrist"][j]), red(S["wrist"])
            iou = float((rm & sm).sum() / max((rm | sm).sum(), 1)) if (rm.sum() > 30 or sm.sum() > 30) else np.nan
            if not np.isnan(iou) and iou < args.min_iou:
                dropped += 1
                continue
            out["case"].append(i)
            out["frame"].append(j)
            out["state"].append(S["state"])
            out["real_front"].append(log["front"][j])
            out["real_wrist"].append(log["wrist"][j])
            out["sim_front"].append(S["front"])
            out["sim_wrist"].append(S["wrist"])
            out["iou"].append(iou)
            kept += 1
        # the case frame itself must be in: it is the fitted one
        print(f"case {i:2d} {name}: kept {kept}, dropped {dropped} (frames 0..{last}, close at {last + FRAMES_BEFORE_CLOSE})",
              flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **{k: np.asarray(v) for k, v in out.items()})
    iou = np.asarray(out["iou"], float)
    print(f"{len(out['case'])} pairs from {len(set(out['case']))} cases -> {args.out}; "
          f"wrist cube IoU median {np.nanmedian(iou):.2f} where visible ({np.isfinite(iou).sum()} frames)")


if __name__ == "__main__":
    main()
