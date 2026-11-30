"""Four-way validation videos: fresh TE vs exact saved no-TE/PPO targets.

No training or scene edits. Saved chunk boundaries verify the reconstructed
30 Hz trajectories before rendering. Inspection curtains are translucent only
in the rendered MjvScene, never in policy observations or collision geometry.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import av
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw
from recording.archive import capture_state, restore_state
from recording.self_collision import RecordingCollisionChecker

from learning.render_contact_comparison import text
from learning.residual_task import sha256, wire_world
from learning.visual_test_suite import VisualScenarioEnv, apply_case_appearance

REPO = Path(__file__).resolve().parents[2]
W, H, HEADER, TOP = 960, 450, 60, 60


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def saved_panel(suite, report_path, case, expected_initial, title, *, pose_tolerance=2e-5):
    report = json.loads(report_path.read_text())
    if (
        report["suite_sha256"] != sha256(suite / "manifest.json")
        or report["temporal_ensemble_coeff"] is not None
    ):
        raise ValueError("Saved validation uses a different suite or controller")
    row = next(r for r in report["rows"] if r["case"] == case["id"])
    trace = Path(report["traces"]) / (case["id"] + ".npz")
    with np.load(trace) as z:
        boundaries = z["chunk_boundary_states"].copy()
        targets = z["joint_targets"].copy()
        bin_position = z["bin_position"].copy()
    np.testing.assert_array_equal(boundaries[0], expected_initial)
    model = mujoco.MjModel.from_binary_path(str(suite / "model.mjb"))
    model.body_pos[model.body("box").id] = bin_position
    apply_case_appearance(model, case)
    world = wire_world(model)
    restore_state(model, world.data, boundaries[0])
    manifest = json.loads((suite / "manifest.json").read_text())
    states = [boundaries[0].copy()]
    errors = []
    position_errors, velocity_errors = [], []
    reference_data = mujoco.MjData(model)
    for k, target in enumerate(targets, 1):
        world.data.ctrl[world.actuators] = world.to_ctrl(target)
        for _ in range(manifest["substeps"]):
            mujoco.mj_step(model, world.data)
        mujoco.mj_forward(model, world.data)
        state = capture_state(model, world.data)
        if k % report["horizon"] == 0 or k == len(targets):
            index = (k + report["horizon"] - 1) // report["horizon"]
            error = float(np.max(np.abs(state - boundaries[index])))
            errors.append(error)
            restore_state(model, reference_data, boundaries[index])
            position_error = float(
                np.max(np.abs(world.data.qpos - reference_data.qpos))
            )
            velocity_error = float(
                np.max(np.abs(world.data.qvel - reference_data.qvel))
            )
            position_errors.append(position_error)
            velocity_errors.append(velocity_error)
            if position_error > pose_tolerance:
                raise ValueError(
                    f"Replay pose mismatch: {case['id']} {title}, tick {k}: {position_error}"
                )
            # Warm-start/contact-solver state can diverge in an independent
            # replay. Anchor every recorded boundary (one executed chunk apart)
            # and verify physical poses, rather than accumulating that drift.
            state = boundaries[index].copy()
            restore_state(model, world.data, state)
        states.append(state)
    return dict(
        title=title,
        model=model,
        states=np.asarray(states),
        row=row,
        provenance=dict(
            report=str(report_path),
            trace_sha256=sha256(trace),
            maximum_boundary_state_error=max(errors, default=0.0),
            maximum_boundary_qpos_error=max(position_errors, default=0.0),
            maximum_boundary_qvel_error=max(velocity_errors, default=0.0),
            reconstruction="recorded targets with exact saved-state anchors every chunk",
        ),
    )


def fresh_te(suite, index, policy, pre, post, device, seed):
    scene = VisualScenarioEnv(suite, index)
    try:
        obs, _ = scene.reset(seed=seed)
        world = scene._ensure_world()
        checker = RecordingCollisionChecker(world.model)
        contact = None

        def observe_contact(model, data):
            nonlocal contact
            if contact is None:
                contact = checker.check(data)

        if checker.check(world.data):
            raise ValueError("Invalid initial contact")
        scene.physics_step_callback = observe_contact
        policy.reset()
        pre.reset()
        post.reset()
        states, targets = [capture_state(world.model, world.data)], []
        for _ in range(scene._max_episode_steps):
            batch = {
                "observation.state": torch.as_tensor(
                    obs["agent_pos"][None], device=device
                )
            }
            for key, image in obs["pixels"].items():
                batch["observation.images." + key] = (
                    torch.as_tensor(
                        np.moveaxis(image, -1, 0)[None].copy(), device=device
                    ).float()
                    / 255
                )
            with torch.inference_mode():
                target = post(policy.select_action(pre(batch)))[0].cpu().numpy()
            obs, _, _, truncated, info = scene.step(target)
            targets.append(target)
            states.append(capture_state(world.model, world.data))
            off_table = bool(world.data.xpos[world.cube_bodies[0], 2] < -0.03)
            success = bool(info["is_success"]) and contact is None and not off_table
            if success or contact is not None or off_table or truncated:
                break
        row = dict(
            case=scene.case["id"],
            appearance=scene.case["family"],
            success=success,
            failure="collision"
            if contact
            else "cube_off_table"
            if off_table
            else "timeout"
            if truncated
            else "",
            primitive_steps=len(targets),
            forbidden_contact=contact,
        )
        return (
            np.asarray(states),
            np.asarray(targets),
            world.model.body_pos[world.box_body].copy(),
            row,
        )
    finally:
        scene.close()


def render(
    panels,
    case,
    output,
    preview=False,
    *,
    columns=2,
    panel_width=W,
    panel_height=H,
    subtitle=None,
):
    rows = (len(panels) + columns - 1) // columns
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.16, 0, 0.12]
    camera.azimuth, camera.elevation, camera.distance = 145, -27, 0.80
    for panel in panels:
        model = panel["model"]
        model.vis.global_.offwidth = max(panel_width, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(panel_height, model.vis.global_.offheight)
        panel.update(
            data=mujoco.MjData(model),
            renderer=mujoco.Renderer(model, height=panel_height, width=panel_width),
            last_index=-1,
        )
    nframes = max(len(p["states"]) for p in panels) + 30
    container = None
    try:
        if not preview:
            container = av.open(str(output), "w")
            stream = container.add_stream("libx264", rate=30)
            stream.width, stream.height, stream.pix_fmt = (
                columns * panel_width,
                TOP + rows * (panel_height + HEADER),
                "yuv420p",
            )
            stream.options = {"crf": "20", "preset": "fast"}
        for frame in [0, 60, 360] if preview else range(nframes):
            canvas = Image.new(
                "RGB",
                (columns * panel_width, TOP + rows * (panel_height + HEADER)),
                (16, 22, 31),
            )
            draw = ImageDraw.Draw(canvas)
            text(
                draw,
                (18, 4),
                f"{case['id']} | {case['family']} appearance | t={frame / 30:.2f}s | real-time 30 fps",
                24,
            )
            text(
                draw,
                (18, 33),
                subtitle
                or "Matched saved start | TE: fresh float32 rollout | other panels: original pilot replays | common inspection camera",
                18,
            )
            for j, panel in enumerate(panels):
                index = min(frame, len(panel["states"]) - 1)
                ended = frame >= len(panel["states"]) - 1
                if index != panel["last_index"]:
                    restore_state(panel["model"], panel["data"], panel["states"][index])
                    option = mujoco.MjvOption()
                    option.geomgroup[:] = 0
                    option.geomgroup[:3] = 1
                    panel["renderer"].update_scene(
                        panel["data"], camera=camera, scene_option=option
                    )
                    for geom in panel["renderer"].scene.geoms[
                        : panel["renderer"].scene.ngeom
                    ]:
                        if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and (
                            panel["model"].geom(geom.objid).name or ""
                        ).startswith("paper_curtain_"):
                            geom.rgba[3] = 0.13
                    panel["cached"] = Image.fromarray(panel["renderer"].render().copy())
                    panel["last_index"] = index
                x, y = (
                    (j % columns) * panel_width,
                    TOP + (j // columns) * (panel_height + HEADER),
                )
                canvas.paste(panel["cached"], (x, y + HEADER))
                text(draw, (x + 14, y + 2), panel["title"], 26)
                row = panel["row"]
                label = (
                    ("SUCCESS" if row["success"] else row["failure"].upper())
                    if ended
                    else "RUNNING"
                )
                text(
                    draw,
                    (x + 14, y + 33),
                    f"t={index / 30:.2f}s | {label}"
                    + (" | ended; final frame held" if ended else ""),
                    20,
                    "#74dda9"
                    if ended and row["success"]
                    else "#ffb195"
                    if ended
                    else "#c5d5e6",
                )
            if preview:
                canvas.save(output.with_name(output.stem + f"_preview_{frame:04d}.png"))
            else:
                for packet in stream.encode(av.VideoFrame.from_image(canvas)):
                    container.mux(packet)
            if not preview and frame % 300 == 0:
                print(case["id"], "render", frame, "/", nframes, flush=True)
        if container:
            for packet in stream.encode():
                container.mux(packet)
    finally:
        if container:
            container.close()
        for panel in panels:
            panel["renderer"].close()
    return nframes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=REPO / "outputs/act-ppo/pilot-20k")
    parser.add_argument(
        "--suite",
        type=Path,
        default=REPO
        / "lerobot-tabletop/recordings/sim-varying-1-visual-v1/evaluation/validation",
    )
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
    args.output.mkdir(parents=True, exist_ok=True)
    execution = json.loads((args.run / "execution.json").read_text())
    suite = json.loads((args.suite / "manifest.json").read_text())
    for filename, key in (
        ("model.mjb", "model_sha256"),
        ("states.npz", "states_sha256"),
    ):
        if sha256(args.suite / filename) != suite[key]:
            raise ValueError("Suite changed")
    if (
        sha256(args.suite / "manifest.json")
        != execution["contract"]["validation"]["suite_sha256"]
    ):
        raise ValueError("Pilot used another suite")
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.act import ACTConfig, ACTPolicy

    checkpoint = Path(execution["contract"]["checkpoint"])
    if (
        sha256(checkpoint / "model.safetensors")
        != execution["contract"]["checkpoint_weights_sha256"]
    ):
        raise ValueError("BC checkpoint changed")
    torch.set_num_threads(4)
    torch.manual_seed(execution["arguments"]["seed"])
    config = ACTConfig.from_pretrained(checkpoint)
    config.device, config.temporal_ensemble_coeff, config.n_action_steps = (
        "cuda",
        0.01,
        1,
    )
    policy = (
        ACTPolicy.from_pretrained(checkpoint, config=config)
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    pre, post = make_pre_post_processors(
        config,
        pretrained_path=checkpoint,
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )
    with np.load(args.suite / "states.npz") as z:
        initial_states = z["states"].copy()
    results = []
    for name in args.cases:
        case = next(c for c in suite["cases"] if c["id"] == name)
        index = suite["cases"].index(case)
        te_path = args.output / (name + "_fresh_te.npz")
        te_json = te_path.with_suffix(".json")
        if not te_path.exists():
            states, targets, bin_position, row = fresh_te(
                args.suite,
                index,
                policy,
                pre,
                post,
                "cuda",
                execution["arguments"]["seed"],
            )
            np.savez_compressed(
                te_path, states=states, targets=targets, bin_position=bin_position
            )
            write_json(te_json, row)
        with np.load(te_path) as z:
            states, bin_position = z["states"].copy(), z["bin_position"].copy()
        np.testing.assert_array_equal(states[0], initial_states[index])
        model = mujoco.MjModel.from_binary_path(str(args.suite / "model.mjb"))
        model.body_pos[model.body("box").id] = bin_position
        apply_case_appearance(model, case)
        panels = [
            dict(
                title="ACT 60k + TE (0.01; fresh rollout)",
                model=model,
                states=states,
                row=json.loads(te_json.read_text()),
                provenance=dict(
                    trace=str(te_path),
                    precision="float32",
                    temporal_ensemble_coeff=0.01,
                ),
            )
        ]
        for title, path in (
            ("ACT 60k without TE (4-action prefix)", args.run / "baseline_no_te.json"),
            (
                "ACT + PPO 10,202 transitions | no TE",
                args.run / "checkpoints/000010202/validation.json",
            ),
            (
                "ACT + PPO 20,330 transitions | no TE",
                args.run / "checkpoints/000020330/validation.json",
            ),
        ):
            panels.append(
                saved_panel(args.suite, path, case, initial_states[index], title)
            )
        output = args.output / (name + "_act_te_no_te_ppo10k_ppo20k.mp4")
        if output.exists() and not args.preview:
            raise FileExistsError(output)
        frames = render(panels, case, output, args.preview)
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
