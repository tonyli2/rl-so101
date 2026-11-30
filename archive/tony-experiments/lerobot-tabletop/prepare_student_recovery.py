"""Build actor-only recovery examples across saved human and ACT trajectories."""

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import torch  # noqa: E402
from learning.reachability import _obstacle_contact  # noqa: E402
from learning.residual_task import sha256  # noqa: E402
from learning.student_policy import StudentActor  # noqa: E402
from learning.student_recovery import label_fingerprint, leading_motion_mask  # noqa: E402
from recording.archive import load_episode_archive, restore_state  # noqa: E402
from recording.replay import _joint_state, _metadata, _observation  # noqa: E402
from recording.schema import CAMERAS, JOINTS  # noqa: E402
from recording.self_collision import RecordingCollisionChecker  # noqa: E402
from recording.visual_randomization import apply_profile, augment_image  # noqa: E402
from train_student_bc import ActorExamples  # noqa: E402


def episode_rows(rows, episode):
    indices = np.flatnonzero(rows["episode_index"] == episode)
    np.testing.assert_array_equal(rows["frame_index"][indices], np.arange(len(indices)))
    if not indices.size:
        raise ValueError(f"Missing actor dataset episode {episode}")
    return indices


def cube_contacts(model, data, robot_bodies, cube):
    """Return the robot geoms touching the cube and its deepest support penetration."""
    robot_contacts = set()
    support_penetration = 0.0
    for contact in data.contact:
        if contact.dist > 0:
            continue
        a, b = model.geom_bodyid[contact.geom]
        if a != cube and b != cube:
            continue
        other = int(contact.geom[1] if a == cube else contact.geom[0])
        if model.geom_bodyid[other] in robot_bodies:
            robot_contacts.add(other)
        else:
            support_penetration = max(support_penetration, -float(contact.dist))
    return robot_contacts, support_penetration


def cube_pose_in_gripper(data, gripper, cube):
    """Capture the cube pose relative to the rigid gripper body."""
    inverse = np.empty(4)
    orientation = np.empty(4)
    mujoco.mju_negQuat(inverse, data.xquat[gripper])
    mujoco.mju_mulQuat(orientation, inverse, data.xquat[cube])
    relative = data.xmat[gripper].reshape(3, 3).T @ (
        data.xpos[cube] - data.xpos[gripper]
    )
    return relative, orientation


def place_cube_from_gripper(data, gripper, cube_qadr, local_pose):
    """Restore the same relative cube pose after updating arm kinematics."""
    position, orientation = local_pose
    data.qpos[cube_qadr : cube_qadr + 3] = (
        data.xpos[gripper] + data.xmat[gripper].reshape(3, 3) @ position
    )
    mujoco.mju_mulQuat(
        data.qpos[cube_qadr + 3 : cube_qadr + 7], data.xquat[gripper], orientation
    )


def evenly_spaced(ticks, count):
    if len(ticks) <= count:
        return ticks
    return [ticks[i] for i in np.linspace(0, len(ticks) - 1, count, dtype=int)]


def render_episode(
    episode,
    model,
    states,
    rows,
    indices,
    keep,
    cameras,
    profile,
    frames_per_episode,
    copies,
    sigma,
    rng,
    *,
    camera_size=(480, 640),
    include_clean=False,
):
    """Yield synthetic observations paired with a row's original absolute label."""
    data = mujoco.MjData(model)
    checker = RecordingCollisionChecker(model)
    qadr = [model.joint(name).qposadr[0] for name in JOINTS[:5]]
    ranges = np.asarray([model.joint(name).range for name in JOINTS[:5]])
    cube = model.body("red_cube").id
    cube_qadr = int(model.jnt_qposadr[model.body_jntadr[cube]])
    gripper = model.body("gripper").id
    site = model.site("gripperframe").id
    fingers = {
        geom
        for geom in range(model.ngeom)
        if (model.geom(geom).name or "").startswith(("fixed_jaw_", "moving_jaw_"))
    }
    approach, close, in_contact, after_contact = [], [], [], []
    seen_contact = False
    usable = np.flatnonzero(keep[indices])
    for tick in usable if copies else ():
        restore_state(model, data, states[tick])
        contacts, _ = cube_contacts(model, data, checker.robot_bodies, cube)
        seen_contact = seen_contact or bool(contacts)
        if contacts:
            if contacts <= fingers:
                in_contact.append(int(tick))
        elif seen_contact:
            after_contact.append(int(tick))
        else:
            distance = np.linalg.norm(data.site_xpos[site] - data.xpos[cube])
            (close if distance <= 0.10 else approach).append(int(tick))
    if frames_per_episode is not None:
        count = frames_per_episode
        close = evenly_spaced(
            close, min(len(close), max(count // 2, count - len(approach)))
        )
        approach = evenly_spaced(approach, count - len(close))
        in_contact = evenly_spaced(in_contact, count // 2)
        after_contact = evenly_spaced(after_contact, count // 4)
    phase_ticks = {
        tick: phase
        for phase, ticks in (
            ("approach", approach),
            ("alignment", close),
            ("finger_contact", in_contact),
            ("after_contact", after_contact),
        )
        for tick in ticks
    }
    with mujoco.Renderer(model, *camera_size) as renderer:
        for tick in usable if include_clean else sorted(phase_ticks):
            phase = phase_ticks.get(tick)
            row = indices[tick]
            restore_state(model, data, states[tick])
            measured = _joint_state(model, data)
            np.testing.assert_allclose(
                measured,
                rows["observation.state"][row],
                rtol=0,
                atol=2e-5,
                err_msg=f"Replayed observation differs at {episode}:{tick}",
            )
            if include_clean:
                observation = _observation(
                    model, data, renderer, {"camera_map": cameras}
                )
                yield (
                    int(row),
                    measured,
                    apply_camera_effects(observation["pixels"], profile, tick),
                    np.zeros(5),
                    "clean",
                )
            if phase is None:
                continue
            original = data.qpos[qadr].copy()
            cube_pose = None
            if phase == "finger_contact":
                _, support_penetration = cube_contacts(
                    model, data, checker.robot_bodies, cube
                )
                cube_pose = cube_pose_in_gripper(data, gripper, cube)
            for _ in range(copies):
                for _ in range(4):
                    offset = rng.normal(0, sigma, len(qadr))
                    data.qpos[qadr] = np.clip(original + offset, *ranges.T)
                    if cube_pose is not None:
                        mujoco.mj_kinematics(model, data)
                        place_cube_from_gripper(data, gripper, cube_qadr, cube_pose)
                    mujoco.mj_forward(model, data)
                    contacts, penetration = cube_contacts(
                        model, data, checker.robot_bodies, cube
                    )
                    if cube_pose is None:
                        valid_cube = not contacts
                    else:
                        # Reject placing a carried cube through the table or bin.
                        valid_cube = (
                            bool(contacts)
                            and contacts <= fingers
                            and (penetration <= support_penetration + 0.0001)
                        )
                    if (
                        checker.check(data) is None
                        and not _obstacle_contact(model, data, checker)
                        and valid_cube
                    ):
                        break
                else:
                    continue
                observation = _observation(
                    model, data, renderer, {"camera_map": cameras}
                )
                yield (
                    int(row),
                    observation["agent_pos"],
                    apply_camera_effects(observation["pixels"], profile, tick),
                    np.rad2deg(data.qpos[qadr] - original),
                    phase,
                )


def apply_camera_effects(pixels, profile, tick):
    if profile is None or profile["variant"] == 0:
        return pixels
    return {
        key: augment_image(image, profile, i, tick)
        for i, (key, image) in enumerate(pixels.items())
    }


def archived_human_episode(bundle, source, rows):
    manifest, arrays, model = load_episode_archive(
        bundle / "all", source["episode_uuid"]
    )
    metadata = _metadata(manifest)
    indices = episode_rows(rows, source["episode_index"])
    if not metadata.get("policy_eligible"):
        raise ValueError("Ineligible human trajectory")
    np.testing.assert_array_equal(arrays["applied_actions"], rows["action"][indices])
    # The compiled archive already contains its material and light settings.
    return (
        source["episode_uuid"],
        model,
        arrays["states"],
        indices,
        metadata["camera_map"],
        metadata.get("visual_domain_randomization"),
    )


def human_episodes(bundle, export, rows, rng, limit):
    groups = defaultdict(list)
    training = set(export["train_indices"])
    for row in export["rows"]:
        if row["episode_index"] in training:
            if row["split"] != "train":
                raise ValueError("Human recovery source is outside the training split")
            groups[row["source_episode_uuid"]].append(row)
    held_out = {
        row["source_episode_uuid"] for row in export["rows"] if row["split"] == "eval"
    }
    if groups.keys() & held_out:
        raise ValueError("Overlapping human source families")
    # Pick one appearance per physical trajectory and balance the four variants.
    for i, variants in zip(rng.permutation(len(groups)), groups.values(), strict=True):
        if limit is not None and i >= limit:
            continue
        source = sorted(variants, key=lambda row: row["variant"])[i % len(variants)]
        yield archived_human_episode(bundle, source, rows)


def teacher_episodes(
    teacher_export, attempts, rows, train_families, limit, *, nominal=False
):
    bundle = Path(teacher_export["bundle"])
    model_path = bundle / "model.mjb"
    manifest = json.loads((bundle / "manifest.json").read_text())
    if (
        sha256(bundle / "manifest.json") != teacher_export["bundle_manifest_sha256"]
        or sha256(model_path) != manifest["model_sha256"]
    ):
        raise ValueError("Teacher scene no longer matches the collection export")
    seeds = teacher_export["actor_episode_seeds"][:limit]
    for episode, seed in enumerate(seeds):
        path = attempts / f"attempt-{seed - teacher_export['seed']:06d}.npz"
        indices = episode_rows(rows, episode)
        with np.load(path, allow_pickle=False) as archive:
            info = json.loads(archive["metadata"].item())
            if (
                info["seed"] != seed
                or info["outcome"] != "success"
                or info["first_contact"] is not None
                or info["source_uuid"] not in train_families
            ):
                raise ValueError(f"Ineligible ACT trajectory {path}")
            np.testing.assert_array_equal(archive["action"], rows["action"][indices])
            states = archive["states"]
        model = mujoco.MjModel.from_binary_path(str(model_path))
        model.body_pos[model.body("box").id] = info["layout"]["bin_position"]
        profile = None if nominal else info["profile"]
        if profile is not None:
            apply_profile(model, profile)
        yield f"act-seed-{seed}", model, states, indices, CAMERAS, profile


def prepare(
    bundle,
    teacher_root,
    attempts,
    output,
    *,
    frames_per_episode=24,
    copies=3,
    sigma_deg=2.5,
    limit=None,
):
    if output.exists():
        raise FileExistsError(output)
    human_manifest = bundle / "export.json"
    teacher_manifest = teacher_root / "export.json"
    human_export = json.loads(human_manifest.read_text())
    teacher_export = json.loads(teacher_manifest.read_text())
    human = ActorExamples(bundle / "all", human_export["train_indices"])
    teacher = ActorExamples(teacher_root / "actor")
    columns = ("episode_index", "frame_index", "observation.state", "action")
    sources = [dataset.columns(*columns) for dataset in (human, teacher)]
    clean_label_sha256 = label_fingerprint(
        *(np.concatenate([rows[key] for rows in sources]) for key in columns[2:])
    )
    stats = json.loads((bundle / "all/meta/stats.json").read_text())
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    actor = StudentActor(stats, pretrained=True).cuda().eval()
    seed = 1000
    rng = np.random.default_rng(seed)
    codec = pa.Codec("zstd", compression_level=1)
    train_families = {
        row["source_episode_uuid"]
        for row in human_export["rows"]
        if row["split"] == "train"
    }
    episodes = (
        human_episodes(bundle, human_export, sources[0], rng, limit),
        teacher_episodes(teacher_export, attempts, sources[1], train_families, limit),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    clean_rows, measured, joint_offsets, offsets, detail, phases = (
        [],
        [],
        [],
        [0],
        [],
        [],
    )
    pending = []
    feature_shape = None
    started = time.monotonic()
    with TemporaryDirectory(prefix=".recovery-", dir=output.parent) as stage:
        stage = Path(stage) / output.name
        stage.mkdir()
        with (stage / "features.zstd").open("wb", buffering=1024 * 1024) as stream:

            def encode_pending():
                nonlocal feature_shape
                if not pending:
                    return
                images = {
                    key: torch.from_numpy(
                        np.stack([pixels[name] for pixels in pending])
                    )
                    .permute(0, 3, 1, 2)
                    .cuda()
                    for key, name in zip(actor.camera_keys, CAMERAS, strict=True)
                }
                with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
                    encoded = (
                        torch.stack(actor.encode_images(images), dim=1)
                        .cpu()
                        .contiguous()
                    )
                feature_shape = list(encoded.shape[1:])
                for frame in encoded.view(torch.uint16).numpy():
                    packed = codec.compress(memoryview(frame).cast("B"))
                    offsets.append(offsets[-1] + stream.write(packed))
                pending.clear()

            for source_id, (rows, generator) in enumerate(
                zip(sources, episodes, strict=True)
            ):
                keep = leading_motion_mask(rows)
                contact_frames = 0
                for name, model, states, indices, cameras, profile in generator:
                    before = len(clean_rows)
                    phase_counts = Counter()
                    for row, joints, pixels, delta, phase in render_episode(
                        name,
                        model,
                        states,
                        rows,
                        indices,
                        keep,
                        cameras,
                        profile,
                        frames_per_episode,
                        copies,
                        np.deg2rad(sigma_deg),
                        rng,
                    ):
                        clean_rows.append(row + (len(human) if source_id else 0))
                        measured.append(joints)
                        joint_offsets.append(delta)
                        pending.append(pixels)
                        phases.append(phase)
                        phase_counts[phase] += 1
                        if len(pending) == 24:
                            encode_pending()
                    contact_frames += phase_counts["finger_contact"]
                    detail.append(
                        {
                            "source": ("human", "ACT")[source_id],
                            "episode": name,
                            "frames": len(clean_rows) - before,
                            "within_10cm": phase_counts["alignment"],
                            "phase_counts": dict(phase_counts),
                        }
                    )
                    if len(detail) % 5 == 0:
                        print(
                            f"Cached {len(clean_rows)} recovery examples from {len(detail)} episodes "
                            f"in {time.monotonic() - started:.1f}s",
                            flush=True,
                        )
                if not contact_frames:
                    raise ValueError(
                        f"No finger-contact recovery frames from source {source_id}"
                    )
            encode_pending()
        if len(offsets) != len(clean_rows) + 1 or not feature_shape:
            raise RuntimeError("Incomplete recovery features")
        np.savez(
            stage / "rows.npz",
            clean_row=clean_rows,
            joints=measured,
            offsets=offsets,
            arm_perturbation_deg=joint_offsets,
            phase=phases,
        )
        config = {
            "version": 1,
            "human_export_sha256": sha256(human_manifest),
            "teacher_export_sha256": sha256(teacher_manifest),
            "clean_label_sha256": clean_label_sha256,
            "feature_shape": feature_shape,
            "frames": len(clean_rows),
            "frames_per_episode": frames_per_episode,
            "copies": copies,
            "sigma_deg": sigma_deg,
            "seed": seed,
            "episodes": detail,
            "stage": "approach, alignment, finger contact and carry, then release or recovery",
            "phase_counts": dict(Counter(phases)),
            "seconds": time.monotonic() - started,
        }
        (stage / "manifest.json").write_text(json.dumps(config, indent=2) + "\n")
        stage.rename(output)
    print(f"Saved {len(clean_rows)} recovery examples to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--teacher-root", type=Path, required=True)
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--limit-per-source", type=int, help="Use a subset for a smoke test."
    )
    args = parser.parse_args()
    if args.limit_per_source is not None and args.limit_per_source < 1:
        parser.error("--limit-per-source must be positive")
    prepare(
        args.bundle,
        args.teacher_root,
        args.attempts,
        args.output,
        limit=args.limit_per_source,
    )


if __name__ == "__main__":
    main()
