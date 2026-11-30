"""Three-panel saved validation replay: TE, no-TE prefix4, no-TE full100."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from learning.render_act_ppo_comparison import REPO, render, saved_panel, write_json
from learning.residual_task import sha256
from learning.visual_test_suite import apply_case_appearance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=[
            "source01_variant0",
            "source01_variant1",
            "source06_variant0",
            "source43_variant0",
        ],
    )
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    suite = (
        REPO
        / "lerobot-tabletop/recordings/sim-varying-1-visual-v1/evaluation/validation"
    )
    pilot = REPO / "outputs/act-ppo/pilot-20k"
    te_root = pilot / "diagnostics/videos"
    full_report = REPO / "outputs/act-ppo/no-te-full100-validation/validation.json"
    manifest = json.loads((suite / "manifest.json").read_text())
    for name, key in (("model.mjb", "model_sha256"), ("states.npz", "states_sha256")):
        if sha256(suite / name) != manifest[key]:
            raise ValueError("Frozen suite changed")
    te_manifest = json.loads((te_root / "manifest.json").read_text())
    with np.load(suite / "states.npz") as z:
        starts, bins = z["states"].copy(), z["bin_positions"].copy()
    results = []
    for name in args.cases:
        case = next(c for c in manifest["cases"] if c["id"] == name)
        index = manifest["cases"].index(case)
        source = next(c for c in te_manifest if c["case"] == name)["panels"][0]
        te_trace = te_root / (name + "_fresh_te.npz")
        with np.load(te_trace) as z:
            states, bin_position = z["states"].copy(), z["bin_position"].copy()
        np.testing.assert_array_equal(states[0], starts[index])
        np.testing.assert_array_equal(bin_position, bins[index])
        model = mujoco.MjModel.from_binary_path(str(suite / "model.mjb"))
        model.body_pos[model.body("box").id] = bin_position
        apply_case_appearance(model, case)
        panels = [
            dict(
                title="ACT + TE | replan every tick",
                model=model,
                states=states,
                row=source["outcome"],
                provenance=dict(
                    trace=str(te_trace),
                    trace_sha256=sha256(te_trace),
                    precision="float32",
                    temporal_ensemble_coeff=0.01,
                ),
            )
        ]
        for title, report_path in (
            ("No TE | 4-action prefix (old)", pilot / "baseline_no_te.json"),
            ("No TE | full 100-action chunk", full_report),
        ):
            panels.append(saved_panel(suite, report_path, case, starts[index], title))
        output = args.output / (name + "_te_vs_no_te_prefix4_vs_full100.mp4")
        if output.exists() and not args.preview:
            raise FileExistsError(output)
        frames = render(
            panels,
            case,
            output,
            args.preview,
            columns=3,
            panel_width=640,
            panel_height=540,
            subtitle="Same ACT weights, saved start and scene | no PPO | 30 Hz control | inspection view | ended panels freeze",
        )
        results.append(
            dict(
                case=name,
                file=output.name,
                frames=frames,
                fps=30,
                panels=[
                    dict(title=p["title"], outcome=p["row"], provenance=p["provenance"])
                    for p in panels
                ],
            )
        )
        write_json(
            args.output
            / ("preview_manifest.json" if args.preview else "manifest.json"),
            results,
        )
        print("PREVIEW" if args.preview else "SAVED", output, flush=True)


if __name__ == "__main__":
    main()
