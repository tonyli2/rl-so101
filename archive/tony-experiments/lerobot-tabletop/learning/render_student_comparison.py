"""Make side-by-side inspection videos from verified student and ACT rollouts."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from recording.archive import capture_state, restore_state  # noqa: E402

from learning.render_act_ppo_comparison import render, write_json  # noqa: E402
from learning.residual_task import sha256, wire_world  # noqa: E402
from learning.visual_test_suite import apply_case_appearance  # noqa: E402


def replay_panel(suite, case, start, bin_position, directory, title, substeps):
    record_path = directory / f"{case['id']}.json"
    trace_path = record_path.with_suffix(".npz")
    record = json.loads(record_path.read_text())
    if record["scenario_id"] != case["id"]:
        raise ValueError(f"Wrong record for {case['id']}")
    with np.load(trace_path) as trace:
        targets, positions = trace["targets"], trace["positions"]
    if len(targets) != record["steps"] or len(positions) != len(targets) + 1:
        raise ValueError(f"Incorrect trajectory length for {record_path}")

    model = mujoco.MjModel.from_binary_path(str(suite / "model.mjb"))
    world = wire_world(model)
    model.body_pos[world.box_body] = bin_position
    apply_case_appearance(model, case)
    restore_state(model, world.data, start)
    states = [capture_state(model, world.data)]
    largest_error = float(np.max(np.abs(world.joint_state() - positions[0])))
    for index, target in enumerate(targets, 1):
        world.data.ctrl[world.actuators] = world.to_ctrl(target)
        mujoco.mj_step(model, world.data, nstep=substeps)
        mujoco.mj_forward(model, world.data)
        largest_error = max(
            largest_error, float(np.max(np.abs(world.joint_state() - positions[index])))
        )
        states.append(capture_state(model, world.data))
    cube_error = float(
        np.linalg.norm(
            world.data.xpos[world.cube_bodies[0]] - record["cube_final_position"]
        )
    )
    if largest_error > 0.002 or cube_error > 0.0001:
        raise ValueError(
            f"Replay drift for {record_path}: {largest_error=}, {cube_error=}"
        )
    return {
        "title": title,
        "model": model,
        "states": np.stack(states),
        "row": {"success": record["task_success"], "failure": record["failure"]},
        "provenance": {
            "trace": str(trace_path.resolve()),
            "trace_sha256": sha256(trace_path),
            "elapsed_sim_seconds": record["sim_seconds"],
            "maximum_joint_replay_error_in_recorded_units": largest_error,
            "final_cube_replay_error_m": cube_error,
            "collision_free_placement": record["collision_free_success"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--student-results", type=Path, required=True)
    parser.add_argument("--act-evaluation", type=Path, required=True)
    parser.add_argument("--act-checkpoint", default="040000")
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    suite = args.suite
    manifest = json.loads((suite / "manifest.json").read_text())
    if not manifest.get("overhead_camera_refit") or manifest["fps"] != 30:
        raise ValueError("Expected a refit validation suite at 30 Hz")
    for filename, key in (
        ("model.mjb", "model_sha256"),
        ("states.npz", "states_sha256"),
    ):
        if sha256(suite / filename) != manifest[key]:
            raise ValueError(f"Incorrect suite checksum for {filename}")
    suite_hash = sha256(suite / "manifest.json")
    student_conditions = json.loads(
        (args.student_results / "execution.json").read_text()
    )
    act_conditions = json.loads((args.act_evaluation / "execution.json").read_text())
    if any(
        settings["suite_sha256"] != suite_hash
        for settings in (student_conditions, act_conditions)
    ):
        raise ValueError("Validation records use a different suite")
    if (
        act_conditions["temporal_ensemble_coeff"] != 0.01
        or act_conditions["n_action_steps"] != 1
    ):
        raise ValueError("Expected ACT temporal ensembling at 0.01")
    actor_id = json.loads((args.student_results / "summary.json").read_text())[
        "checkpoint"
    ]
    student_updates = int(actor_id.rsplit("-", 1)[-1])
    act_updates = int(args.act_checkpoint)
    act_results = args.act_evaluation / "results" / args.act_checkpoint
    cases = {c["id"]: c for c in manifest["cases"]}
    args.output.mkdir(parents=True, exist_ok=False)
    videos = []
    with np.load(suite / "states.npz") as resets:
        for name in args.cases:
            case = cases[name]
            index = case["index"]
            start, bin_position = (
                resets["states"][index],
                resets["bin_positions"][index],
            )
            panels = [
                replay_panel(
                    suite,
                    case,
                    start,
                    bin_position,
                    directory,
                    title,
                    manifest["substeps"],
                )
                for directory, title in (
                    (
                        args.student_results,
                        f"Human-only actor at {student_updates // 1000}k",
                    ),
                    (act_results, f"Frozen ACT at {act_updates // 1000}k with TE"),
                )
            ]
            if (
                panels[0]["row"]["success"]
                or not panels[1]["provenance"]["collision_free_placement"]
            ):
                raise ValueError(
                    f"Expected a student failure and clean ACT placement for {name}"
                )
            movie = args.output / f"{name}_student_vs_act.mp4"
            frames = render(
                panels,
                case,
                movie,
                subtitle="Same reset and appearance | saved-command replay | matched inspection camera",
            )
            videos.append(
                {
                    "case": name,
                    "file": movie.name,
                    "frames": frames,
                    "fps": 30,
                    "panels": [
                        {"title": p["title"], **p["row"], **p["provenance"]}
                        for p in panels
                    ],
                }
            )
            write_json(
                args.output / "manifest.json",
                {"suite_sha256": suite_hash, "videos": videos},
            )
            print(f"SAVED {movie}", flush=True)


if __name__ == "__main__":
    main()
