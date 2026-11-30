"""Training-only frozen scene resets, privileged features and native ACT adapter."""

import hashlib
import json
from pathlib import Path

import env as tabletop
import gymnasium as gym
import mujoco
import numpy as np
from mounts.enclosure import update_paper_scene
from recording.archive import (
    STATE_MASK,
    capture_state,
    load_episode_archive,
    restore_state,
)
from recording.layout import LayoutSampler
from recording.schema import JOINTS, applied_action
from recording.self_collision import RecordingCollisionChecker

from learning.residual_ppo import MinMax, assert_frozen
from learning.tabletop import EvaluationEnv

STATE_FIELDS = (
    ("joint_position_deg_gripper_percent", 6),
    ("joint_velocity_deg_s_gripper_percent_s", 6),
    ("cube_position_world_m", 3),
    ("cube_quaternion_wxyz", 4),
    ("cube_linear_velocity_world_m_s", 3),
    ("cube_angular_velocity_world_rad_s", 3),
    ("bin_position_world_m", 3),
    ("bin_quaternion_wxyz", 4),
)


def privileged_state(world):
    """32 scalars; coordinate frames are explicit and stable across episodes."""
    model, data = world.model, world.data
    cube, box = world.cube_bodies[0], world.box_body
    velocity = np.rad2deg(data.qvel[world.dofs])
    velocity[5] = data.qvel[world.dofs[5]] / (world.hi[5] - world.lo[5]) * 100
    spatial = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, cube, spatial, 0)
    return np.concatenate(
        [
            world.joint_state(),
            velocity,
            data.xpos[cube],
            data.xquat[cube],
            spatial[3:],
            spatial[:3],
            data.xpos[box],
            data.xquat[box],
        ]
    ).astype(np.float32)


def wire_world(model, data=None):
    world = tabletop._World.__new__(tabletop._World)
    world.model, world.data = model, data or mujoco.MjData(model)
    joint_ids = [model.joint(n).id for n in JOINTS]
    world.qadr, world.dofs = model.jnt_qposadr[joint_ids], model.jnt_dofadr[joint_ids]
    world.actuators = np.array([model.actuator(n).id for n in JOINTS])
    world.lo, world.hi = model.actuator_ctrlrange[world.actuators].T.copy()
    world.cube_bodies = [model.body("red_cube").id]
    world.box_body = model.body("box").id
    return world


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_bundle(source, export, checkpoint, reference, destination):
    """Only training source families contribute resets or normalization statistics."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    metadata = json.loads(Path(export).read_text())
    rows = metadata["rows"]
    train = {r["source_episode_uuid"] for r in rows if r["split"] == "train"}
    held = {r["source_episode_uuid"] for r in rows if r["split"] != "train"}
    if not train or train & held:
        raise ValueError("Source-family leakage or empty training split")
    for filename in ("config.json", "model.safetensors"):
        if not (Path(checkpoint) / filename).is_file():
            raise FileNotFoundError(Path(checkpoint) / filename)
    starts, bins, states, actions, provenance = [], [], [], [], []
    first_model, instruction, substeps = None, None, None
    for uuid in sorted(train):
        manifest, archive, model = load_episode_archive(source, uuid)
        if not manifest["metadata"].get("policy_eligible"):
            raise ValueError(f"Ineligible training source {uuid}")
        if first_model is None:
            first_model = model
            instruction = manifest["metadata"]["task"]
            substeps = manifest["metadata"]["substeps"]
        if (
            model.names != first_model.names
            or model.opt.timestep != first_model.opt.timestep
            or manifest["metadata"]["fps"] != 30
        ):
            raise ValueError("Training scenes have incompatible layouts/timing")
        for field in (
            "body_mass",
            "body_inertia",
            "geom_size",
            "geom_friction",
            "actuator_ctrlrange",
        ):
            if not np.array_equal(getattr(model, field), getattr(first_model, field)):
                raise ValueError(f"Training scene physical mismatch: {field}")
        world = wire_world(model)
        restore_state(model, world.data, archive["states"][0])
        if RecordingCollisionChecker(model).check(world.data):
            raise ValueError(f"Invalid initial contact in training source {uuid}")
        starts.append(capture_state(model, world.data))
        bins.append(world.data.xpos[world.box_body].copy())
        for state in archive["states"]:
            # Features need kinematics/velocities, not a collision/constraint
            # solve at every archived frame. No simulated transitions occur.
            mujoco.mj_setState(model, world.data, state, STATE_MASK)
            mujoco.mj_kinematics(model, world.data)
            mujoco.mj_comPos(model, world.data)
            mujoco.mj_comVel(model, world.data)
            states.append(privileged_state(world))
        actions.append(archive["applied_actions"])
        provenance.append(
            {
                "uuid": uuid,
                "episode_index": manifest["episode_index"],
                "scene_id": manifest["scene_id"],
                "arrays_sha256": manifest["arrays_sha256"],
            }
        )
        print(f"Prepared source {len(provenance)}/{len(train)}: {uuid}", flush=True)
    # Collection randomizes the static bin in each saved model. Restore measured
    # nominal centres before constructing the same collection sampler.
    task = json.loads(
        Path(__file__).parents[1].joinpath("mounts/config.json").read_text()
    )["task"]
    first_model.body_pos[first_model.body("box").id] = task["box_position"]
    first_model.body_pos[first_model.body("red_cube").id] = task["cube_position"]
    x, a = np.asarray(states), np.concatenate(actions)
    destination.mkdir(parents=True)
    mujoco.mj_saveModel(first_model, str(destination / "model.mjb"))
    np.savez_compressed(
        destination / "training.npz",
        starts=starts,
        bins=bins,
        state_low=x.min(0),
        state_high=x.max(0),
        action_low=a.min(0),
        action_high=a.max(0),
    )
    result = dict(
        schema_version=1,
        source=str(source.resolve()),
        checkpoint=str(Path(checkpoint).resolve()),
        reference=str(Path(reference).resolve()),
        export_sha256=sha256(export),
        model_sha256=sha256(destination / "model.mjb"),
        training_sha256=sha256(destination / "training.npz"),
        sources=provenance,
        excluded_source_uuids=sorted(held),
        state_fields=STATE_FIELDS,
        checkpoint_weights_sha256=sha256(Path(checkpoint) / "model.safetensors"),
        checkpoint_config_sha256=sha256(Path(checkpoint) / "config.json"),
        fps=30,
        substeps=substeps,
        instruction=instruction,
        deadline=900,
        temporal_ensemble_coeff=0.01,
        appearance="nominal",
        residual_scale=0.1,
        layout_protocol=LayoutSampler.protocol,
        action_half_ranges=((a.max(0) - a.min(0)) / 2).tolist(),
    )
    (destination / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


class FrozenACT:
    """Native LeRobot preprocessing/postprocessing, batch size one and fresh TE state."""

    def __init__(self, checkpoint, device="cuda"):
        import torch
        from lerobot.envs.utils import preprocess_observation
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.act import ACTConfig, ACTPolicy

        self.torch, self.device = torch, device
        self.convert = preprocess_observation
        cfg = ACTConfig.from_pretrained(checkpoint)
        cfg.device = device
        cfg.n_action_steps, cfg.temporal_ensemble_coeff = 1, 0.01
        self.policy = (
            ACTPolicy.from_pretrained(checkpoint, config=cfg).to(device).eval()
        )
        self.policy.requires_grad_(False)
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=checkpoint)
        assert_frozen(self.policy)

    def reset(self):
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def action(self, observation, task):
        batch = {
            "agent_pos": observation["agent_pos"][None],
            "pixels": {k: v[None] for k, v in observation["pixels"].items()},
        }
        batch = self.convert(batch)
        batch["task"] = [task]
        with (
            self.torch.inference_mode(),
            self.torch.autocast(
                device_type=self.device.split(":")[0],
                dtype=self.torch.float16,
                enabled=self.device.startswith("cuda"),
            ),
        ):
            action = self.post(self.policy.select_action(self.pre(batch)))
        return action[0].detach().cpu().numpy().astype(np.float32)


class TrainingScene(EvaluationEnv):
    """Exact archived physics, existing collection sampler and opaque camera curtains."""

    def __init__(self, bundle, camera_size=(480, 640)):
        self.bundle = Path(bundle)
        self.manifest = json.loads((self.bundle / "manifest.json").read_text())
        for name, key in (
            ("model.mjb", "model_sha256"),
            ("training.npz", "training_sha256"),
        ):
            if sha256(self.bundle / name) != self.manifest[key]:
                raise ValueError(f"Bundle checksum mismatch: {name}")
        with np.load(self.bundle / "training.npz") as saved:
            self.starts = saved["starts"].copy()
            self.start_bins = saved["bins"].copy()
        self.sampler = None
        super().__init__(
            fps=30,
            episode_length=900,
            observation_height=camera_size[0],
            observation_width=camera_size[1],
            cameras={"overhead": "overhead", "wrist": "wrist_cam"},
            terminate_on_success=False,
        )

    def _ensure_world(self):
        if self._world is None:
            world = wire_world(
                mujoco.MjModel.from_binary_path(str(self.bundle / "model.mjb"))
            )
            world.substeps = self.manifest["substeps"]
            world.instruction = self.manifest["instruction"]
            world.renderer = mujoco.Renderer(world.model, self.height, self.width)
            self._world = world
        return self._world

    def _obs(self, world):
        pixels = {}
        for key, camera in self.cameras.items():
            update_paper_scene(world.renderer, world.model, world.data, camera)
            pixels[key] = world.renderer.render().copy()
        return {"agent_pos": world.joint_state(), "pixels": pixels}

    def _sample_layout(self, start_index):
        return self.sampler.sample()

    def reset(self, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        world = self._ensure_world()
        if self.sampler is None:
            self.sampler = LayoutSampler(world, self.manifest["reference"], 0, 640, 480)
        self.sampler.rng = self.np_random
        checker = RecordingCollisionChecker(world.model)
        for _ in range(100):
            index = int(self.np_random.integers(len(self.starts)))
            restore_state(world.model, world.data, self.starts[index])
            # The sampled arm pose is stationary at reset: avoid a queued target
            # from collection causing motion before the first teacher action.
            world.data.qvel[:] = 0
            world.data.qacc_warmstart[:] = 0
            world.data.ctrl[world.actuators] = world.data.qpos[world.qadr]
            layout = self._sample_layout(index)
            if (
                checker.check(world.data) is None
                and self.sampler.validate_start() is None
            ):
                break
        else:
            raise RuntimeError("Could not sample a valid training start")
        self._steps, self._settled_steps = 0, 0
        return self._obs(world), {
            "source_uuid": self.manifest["sources"][index]["uuid"],
            "layout": layout,
        }

    def close(self):
        if self.sampler is not None:
            self.sampler.close()
            self.sampler = None
        super().close()


class ResidualTeacherEnv(gym.Env):
    """PPO's action is the raw Gaussian residual, never the combined robot command."""

    def __init__(self, scene, base, bundle):
        self.scene, self.base = scene, base
        with np.load(Path(bundle) / "training.npz") as saved:
            self.state_norm = MinMax(saved["state_low"], saved["state_high"])
            self.action_norm = MinMax(saved["action_low"], saved["action_high"])
        world = scene._ensure_world()
        self.checker = RecordingCollisionChecker(world.model)
        scene.physics_step_callback = self._contact
        self.contact = None
        self.baseline = None
        dim = len(self.state_norm.center) + 6
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (dim,), np.float32)
        # SB3 requires finite Box bounds. Float32 representational bounds do not
        # meaningfully truncate the Gaussian; no +/-1 residual action clipping.
        maximum = np.finfo(np.float32).max
        self.action_space = gym.spaces.Box(-maximum, maximum, (6,), np.float32)

    def _contact(self, model, data):
        if self.contact is None:
            self.contact = self.checker.check(data)

    def _observation(self, image_observation):
        self.last_image_observation = image_observation
        self.baseline = self.base.action(image_observation, self.scene.task_description)
        world = self.scene._ensure_world()
        return np.concatenate(
            [
                self.state_norm.normalize(privileged_state(world)),
                self.action_norm.normalize(self.baseline),
            ]
        ).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.base.reset()
        self.contact = None
        observation, info = self.scene.reset(seed=seed, options=options)
        self.scene.physics_step_callback = self._contact
        world = self.scene._ensure_world()
        if self.checker.check(world.data):
            raise ValueError("Teacher reset contains forbidden contact")
        return self._observation(observation), info

    def step(self, residual):
        residual = np.asarray(residual, np.float32)
        if residual.shape != (6,) or not np.isfinite(residual).all():
            raise ValueError("Residual must be six finite scalars")
        baseline = self.baseline.copy()
        target = self.action_norm.combine(baseline, residual)
        observation, _, terminated, truncated, info = self.scene.step(target)
        world = self.scene._ensure_world()
        self._contact(world.model, world.data)
        collision = self.contact is not None
        off_table = bool(world.data.xpos[world.cube_bodies[0], 2] < -0.03)
        success = bool(info["is_success"]) and not collision
        reward = -1.0 if collision else float(success)
        terminated = collision or off_table or success
        truncated = bool(truncated and not terminated)
        applied, _ = applied_action(world)
        info.update(
            is_success=success,
            collision_free_success=success,
            forbidden_contact=self.contact,
            failure="collision"
            if collision
            else "cube_off_table"
            if off_table
            else "timeout"
            if truncated
            else "",
            base_action=baseline,
            raw_residual=residual.copy(),
            proposed_target=target,
            applied_action=applied,
            clipped=bool(np.max(np.abs(applied - target)) > 1e-4),
        )
        # Also compute terminal observation so SB3 can bootstrap a time limit.
        return self._observation(observation), reward, terminated, truncated, info

    def close(self):
        self.scene.close()
