"""Four appearance variants per source trajectory, with leakage-free native splits."""

import argparse
import hashlib
import json
import os
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np
from lerobot.datasets import VideoEncodingManager
from recording.archive import (
    load_episode_archive,
    mark_committed,
    restore_state,
    snapshot_scene,
    write_episode_archive,
)
from recording.replay import _episodes, _metadata, _observation, validate
from recording.schema import (
    check_encoder,
    create_dataset,
    learning_frame,
    wait_for_encoder_space,
)
from recording.visual_randomization import apply_profile, augment_image, sample_profile

NAMESPACE = uuid.UUID("89535d4c-a797-44be-871b-2d2dd463f933")


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temp, path)


def fingerprint(root):
    files = {}
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Symlink in source: {p}")
        if p.is_file():
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                    h.update(chunk)
            files[p.relative_to(root).as_posix()] = h.hexdigest()
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return digest, files


def make_plan(episodes, seed=20261125, eval_count=5, variants=(0, 1, 2, 3)):
    if len(episodes) <= eval_count:
        raise ValueError("Need more source episodes than eval families")
    selected = set(
        map(
            int,
            np.random.default_rng(seed).choice(
                len(episodes), eval_count, replace=False
            ),
        )
    )
    train = [e for i, e in enumerate(episodes) if i not in selected]
    evaluation = [e for i, e in enumerate(episodes) if i in selected]
    rows = []
    for split, group in [("train", train), ("eval", evaluation)]:
        for e in group:
            for variant in variants:
                identifier = uuid.uuid5(
                    NAMESPACE, e["episode_uuid"] + f":visual-v1:{variant}"
                ).hex
                rows.append(
                    {
                        "episode_index": len(rows),
                        "episode_uuid": identifier,
                        "source_episode_index": e["episode_index"],
                        "source_episode_uuid": e["episode_uuid"],
                        "variant": variant,
                        "split": split,
                    }
                )
    return rows


def export(
    source,
    output,
    *,
    resume=False,
    variants=(1, 2, 3),
):
    source = source.resolve()
    output = output.resolve()
    if source == output or source in output.parents:
        raise ValueError("Output must be separate from source")
    episodes = _episodes(source)
    if len(episodes) != 50:
        raise ValueError("Expected exactly 50 accepted source episodes")
    for e in episodes:
        if not e["metadata"].get("policy_eligible"):
            raise ValueError("Source episode is not an accepted human demonstration")
    print("VERIFYING SOURCE", source, flush=True)
    digest, files = fingerprint(source)
    eval_count = 5 if len(episodes) == 50 else 1
    plan = make_plan(episodes, eval_count=eval_count, variants=variants)
    settings = _metadata(episodes[0])
    train_indices = [r["episode_index"] for r in plan if r["split"] == "train"]
    eval_indices = [r["episode_index"] for r in plan if r["split"] == "eval"]
    control = {
        "version": 1,
        "source": str(source),
        "source_sha256": digest,
        "source_files": files,
        "seed": 20261124,
        "split_seed": 20261125,
        "rows": plan,
        "train_indices": train_indices,
        "eval_indices": eval_indices,
        "test": "Separate fresh rollout scenarios; none copied from these trajectories",
        "original_variant_note": "Intermediate contains only rendered variants 1-3; originals are preserved by assembly.",
        "visual_code_sha256": hashlib.sha256(
            Path(__file__)
            .resolve()
            .parents[1]
            .joinpath("recording/visual_randomization.py")
            .read_bytes()
        ).hexdigest(),
    }
    if output.exists():
        if not resume:
            raise FileExistsError("Output exists; use --resume for this exact export")
        saved = json.loads((output / "export.json").read_text())
        for key in ("source_sha256", "rows", "visual_code_sha256"):
            if saved[key] != control[key]:
                raise ValueError(
                    "Source, split, or augmentation changed; use a new output"
                )
        if saved.get("status") == "complete":
            print("Already complete", output, flush=True)
            return
    else:
        output.mkdir(parents=True)
        atomic_json(output / "export.json", {**control, "status": "running"})
    root = output / "all"
    done = _episodes(root) if (root / "sim_archive/episodes").exists() else []
    if [e["episode_uuid"] for e in done] != [
        r["episode_uuid"] for r in plan[: len(done)]
    ]:
        raise ValueError("Completed episodes do not match frozen export plan")
    if root.exists() and not done:
        raise ValueError("Incomplete first export episode; inspect before restarting")
    started = time.monotonic()
    frames_done = 0
    for row in plan[len(done) :]:
        manifest, arrays, model = load_episode_archive(
            source, row["source_episode_uuid"]
        )
        metadata = _metadata(manifest)
        for key in ("fps", "height", "width", "camera_map"):
            if metadata[key] != settings[key]:
                raise ValueError("Inconsistent source schema")
        profile = sample_profile(row["source_episode_index"], row["variant"])
        apply_profile(model, profile)
        # No integration is performed: restore each original observation state exactly.
        dataset = create_dataset(
            root,
            f"local/{output.name}",
            settings["fps"],
            settings["height"],
            settings["width"],
            resume=root.exists(),
        )
        incomplete = root / "RERENDER_INCOMPLETE.json"
        atomic_json(incomplete, {"output_episode": row, "source_sha256": digest})
        renderer = None
        try:
            scene = snapshot_scene(SimpleNamespace(model=model), root)
            data = mujoco.MjData(model)
            renderer = mujoco.Renderer(model, settings["height"], settings["width"])

            def augment_observation(obs, frame_index):
                for camera_index, key in enumerate(metadata["camera_map"]):
                    obs["pixels"][key] = augment_image(
                        obs["pixels"][key], profile, camera_index, frame_index
                    )
                return obs

            def emit(obs, frame_index):
                wait_for_encoder_space(dataset)
                dataset.add_frame(
                    learning_frame(
                        obs, arrays["applied_actions"][frame_index], metadata["task"]
                    )
                )

            with VideoEncodingManager(dataset):
                # CPU augmentation overlaps rendering/encoding. The small buffer
                # bounds RAM; ordered emission preserves frame/action alignment.
                with ThreadPoolExecutor(max_workers=4) as pool:
                    pending = deque()
                    for i in range(manifest["transition_count"]):
                        restore_state(model, data, arrays["states"][i])
                        obs = _observation(model, data, renderer, metadata)
                        pending.append((i, pool.submit(augment_observation, obs, i)))
                        if len(pending) >= 8:
                            frame_index, future = pending.popleft()
                            emit(future.result(), frame_index)
                    while pending:
                        frame_index, future = pending.popleft()
                        emit(future.result(), frame_index)
                derived = {
                    **metadata,
                    "repo_id": f"local/{output.name}",
                    "source_dataset": str(source),
                    "source_scene_id": manifest["scene_id"],
                    "source_episode_uuid": manifest["episode_uuid"],
                    "source_episode_index": manifest["episode_index"],
                    "visual_domain_randomization": profile,
                    "split": row["split"],
                    "motion_preserved": True,
                    "physics_not_reintegrated": True,
                }
                write_episode_archive(
                    root,
                    row["episode_uuid"],
                    row["episode_index"],
                    scene,
                    arrays,
                    derived,
                )
                check_encoder(dataset)
                dataset.save_episode()
        finally:
            if renderer is not None:
                renderer.close()
            dataset.finalize()
        validate(root, row["episode_uuid"], allow_pending=True)
        mark_committed(root, row["episode_uuid"])
        frames_done += manifest["transition_count"]
        elapsed = time.monotonic() - started
        print(
            "EXPORTED",
            row["episode_index"] + 1,
            "/",
            len(plan),
            row["split"],
            "source",
            row["source_episode_index"],
            "variant",
            row["variant"],
            "frames_per_s",
            round(frames_done / elapsed, 1),
            flush=True,
        )
        atomic_json(
            output / "progress.json",
            {
                "completed_episodes": row["episode_index"] + 1,
                "expected_episodes": len(plan),
                "elapsed_s": elapsed,
            },
        )
    (root / "RERENDER_INCOMPLETE.json").unlink(missing_ok=True)
    # Every committed episode already passed full native validation.
    print("PER-EPISODE VALIDATION COMPLETE", flush=True)
    digest_after, _ = fingerprint(source)
    if digest_after != digest:
        raise RuntimeError("Source changed during export")
    atomic_json(
        output / "export.json",
        {
            **control,
            "status": "complete",
            "intermediate_only": True,
            "total_episodes": len(plan),
            "train_episodes": len(train_indices),
            "eval_episodes": len(eval_indices),
            "source_unchanged": True,
            "normalization": "Intermediate only; final split/statistics set by assembly",
        },
    )
    print("RANDOMIZED STAGE COMPLETE", output, flush=True)
    return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from learning.assemble_visual_dataset import assemble

    assemble(args.source, args.output, resume=args.resume)


if __name__ == "__main__":
    main()
