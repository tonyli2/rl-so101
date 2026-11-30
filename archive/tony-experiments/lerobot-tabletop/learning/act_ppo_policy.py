"""LeRobot ACT mean + Gaussian exploration, SB3 policy interface."""

import copy
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from learning.chunk_distribution import ChunkGaussian


class UnusedExtractor(BaseFeaturesExtractor):
    """SB3 requires an extractor; the actor and critic have separate inputs."""

    def __init__(self, space):
        super().__init__(space, features_dim=space["privileged"].shape[0])

    def forward(self, observations):
        return observations["privileged"]


def processor_stats(checkpoint, filename, registry):
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / filename).read_text())
    step = next(s for s in config["steps"] if s["registry_name"] == registry)
    if any(v != "MEAN_STD" for v in step["config"]["norm_map"].values()):
        raise ValueError(
            "This adapter requires the checkpoint's MEAN_STD normalization"
        )
    return load_file(checkpoint / step["state_file"]), step["config"].get("eps", 1e-8)


def servo_noise_logstd(degrees, action_std, gripper_range_rad):
    """Physical servo-angle sigma -> six checkpoint-normalized log sigmas."""
    scale = torch.as_tensor(action_std, dtype=torch.float32)
    if (
        not math.isfinite(degrees)
        or degrees <= 0
        or not math.isfinite(gripper_range_rad)
        or gripper_range_rad <= 0
        or scale.shape != (6,)
        or not torch.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("Invalid physical exploration scale or action normalization")
    physical = torch.full((6,), float(degrees))
    physical[5] = degrees * math.pi / 180 * 100 / gripper_range_rad
    result = (physical / (scale + 1e-8)).log()
    if (result < -8).any() or (result > -1).any():
        raise ValueError(
            "Physical exploration scale exceeds the policy's log-std bounds"
        )
    return result.tolist()


class ACTChunkPolicy(ActorCriticPolicy):
    def __init__(
        self,
        *args,
        checkpoint,
        horizon=4,
        actor_lr=1e-9,
        critic_lr=1e-5,
        critic_head_lr=1e-4,
        std_lr=3e-6,
        initial_logstd=-5.5,
        train_scope="all",
        noise_correlation=0.0,
        **kwargs,
    ):
        self.checkpoint, self.horizon = str(checkpoint), int(horizon)
        self.actor_lr, self.critic_lr = actor_lr, critic_lr
        self.critic_head_lr = critic_head_lr
        self.std_lr = std_lr
        self.initial_logstd, self.train_scope = initial_logstd, train_scope
        self.noise_correlation = float(noise_correlation)
        if (
            not math.isfinite(self.noise_correlation)
            or not 0 <= self.noise_correlation < 1
        ):
            raise ValueError("Noise correlation must lie in [0, 1)")
        kwargs.update(
            features_extractor_class=UnusedExtractor,
            normalize_images=False,
            ortho_init=False,
        )
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        from lerobot.policies.act import ACTConfig, ACTPolicy

        cfg = ACTConfig.from_pretrained(self.checkpoint)
        cfg.device, cfg.temporal_ensemble_coeff, cfg.n_action_steps = (
            "cpu",
            None,
            self.horizon,
        )
        if not 1 <= self.horizon <= cfg.chunk_size or self.action_space.shape != (
            self.horizon * 6,
        ):
            raise ValueError("Invalid executed chunk length/action dimensions")
        self.actor = ACTPolicy.from_pretrained(self.checkpoint, config=cfg).eval()
        self.actor.requires_grad_(True)
        # The posterior is never evaluated: keep the original deterministic z=0
        # path and its learned latent projection, preserving checkpoint outputs.
        for name, p in self.actor.named_parameters():
            if "vae_encoder" in name or (
                self.train_scope == "decoder"
                and not any(x in name for x in ("decoder", "action_head"))
            ):
                p.requires_grad_(False)
        if self.train_scope not in ("all", "decoder"):
            raise ValueError("train_scope must be all or decoder")
        self.reference = copy.deepcopy(self.actor).requires_grad_(False).eval()
        # Independent pretrained perception; never share mutable actor weights.
        self.critic_encoder = (
            copy.deepcopy(self.actor.model).requires_grad_(True).eval()
        )
        for name in list(self.critic_encoder._modules):
            if name.startswith("vae_encoder") or name in (
                "decoder",
                "decoder_pos_embed",
                "action_head",
            ):
                delattr(self.critic_encoder, name)
        self.privileged_net = nn.Sequential(
            nn.Linear(self.observation_space["privileged"].shape[0], 128), nn.ReLU()
        )
        self.value_net = nn.Sequential(
            nn.Linear(cfg.dim_model + 128, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
        initial = torch.as_tensor(self.initial_logstd, dtype=torch.float32)
        if (
            initial.shape not in (torch.Size([]), torch.Size([6]))
            or not torch.isfinite(initial).all()
        ):
            raise ValueError("initial_logstd must be finite scalar or six joint scales")
        self.log_std = nn.Parameter(initial.expand(self.horizon, 6).clone().reshape(-1))
        stats, self.norm_eps = processor_stats(
            self.checkpoint, "policy_preprocessor.json", "normalizer_processor"
        )
        post, _ = processor_stats(
            self.checkpoint, "policy_postprocessor.json", "unnormalizer_processor"
        )
        self.image_keys = list(cfg.image_features)
        for i, key in enumerate(["observation.state", *self.image_keys]):
            self.register_buffer(f"mean_{i}", stats[key + ".mean"])
            self.register_buffer(f"std_{i}", stats[key + ".std"])
        self.register_buffer("action_mean", post["action.mean"])
        self.register_buffer("action_std", post["action.std"])
        self.optimizer = torch.optim.Adam(
            [
                {
                    "params": [p for p in self.actor.parameters() if p.requires_grad],
                    "lr": self.actor_lr,
                },
                {"params": self.critic_encoder.parameters(), "lr": self.critic_lr},
                {
                    "params": [
                        *self.privileged_net.parameters(),
                        *self.value_net.parameters(),
                    ],
                    "lr": self.critic_head_lr,
                },
                {"params": [self.log_std], "lr": self.std_lr},
            ],
            eps=1e-5,
        )

    def batch(self, obs):
        result = {
            "observation.state": (obs["agent_pos"].float() - self.mean_0)
            / (self.std_0 + self.norm_eps)
        }
        images = []
        for i, key in enumerate(self.image_keys, 1):
            image = obs[key.rsplit(".", 1)[1]].float() / 255
            images.append(
                (image - getattr(self, f"mean_{i}"))
                / (getattr(self, f"std_{i}") + self.norm_eps)
            )
        result["observation.images"] = images
        return result

    def mean(self, obs, reference=False):
        model = self.reference if reference else self.actor
        model.eval()  # eval-mode preserves gradients, but disables dropout/VAE sampling
        return model.model(self.batch(obs))[0][:, : self.horizon].reshape(
            -1, self.horizon * 6
        )

    def get_distribution(self, obs):
        mean = self.mean(obs)
        distribution = self.action_dist.proba_distribution(mean, self.log_std)
        if self.noise_correlation:
            distribution.distribution = ChunkGaussian(
                mean, self.log_std.exp(), self.noise_correlation
            )
        return distribution

    def forward(self, obs, deterministic=False):
        distribution = self.get_distribution(obs)
        actions = distribution.get_actions(deterministic=deterministic)
        return actions, self.predict_values(obs), distribution.log_prob(actions)

    def _predict(self, observation, deterministic=False):
        return self.get_distribution(observation).get_actions(
            deterministic=deterministic
        )

    def evaluate_actions(self, obs, actions):
        return self.evaluate_actions_with_mean(obs, actions)[:3]

    def evaluate_actions_with_mean(self, obs, actions):
        distribution = self.get_distribution(obs)
        mask = obs["action_mask"]
        log_prob = (distribution.distribution.log_prob(actions) * mask).sum(-1)
        entropy = (distribution.distribution.entropy() * mask).sum(-1)
        return (
            self.predict_values(obs),
            log_prob,
            entropy,
            distribution.distribution.mean,
        )

    def encoder_features(self, batch):
        # LeRobot ACT encoder input path, retaining its pretrained zero-z projection.
        m = self.critic_encoder
        state = batch["observation.state"]
        latent = state.new_zeros((state.shape[0], m.config.latent_dim))
        tokens = [m.encoder_latent_input_proj(latent)]
        positions = list(m.encoder_1d_feature_pos_embed.weight.unsqueeze(1))
        if m.config.robot_state_feature:
            tokens.append(m.encoder_robot_state_input_proj(state))
        if m.config.env_state_feature:
            raise ValueError(
                "Unexpected ACT env-state input; privileged state uses a separate branch"
            )
        for image in batch["observation.images"]:
            features = m.backbone(image)["feature_map"]
            pos = m.encoder_cam_feat_pos_embed(features).to(dtype=features.dtype)
            features = m.encoder_img_feat_input_proj(features)
            tokens.extend(features.flatten(2).permute(2, 0, 1).unbind(0))
            positions.extend(pos.flatten(2).permute(2, 0, 1).unbind(0))
        return m.encoder(torch.stack(tokens), pos_embed=torch.stack(positions)).mean(0)

    def predict_values(self, obs):
        self.critic_encoder.eval()
        visual = self.encoder_features(self.batch(obs))
        privileged = self.privileged_net(obs["privileged"].float())
        return self.value_net(torch.cat((visual, privileged), dim=-1))

    def set_training_mode(self, mode):
        # No stochastic layers may change log-probs between collection/update.
        self.training = mode
        self.actor.eval()
        self.reference.eval()
        self.critic_encoder.eval()
        self.privileged_net.train(mode)
        self.value_net.train(mode)

    def _get_constructor_parameters(self):
        return {
            **super()._get_constructor_parameters(),
            "checkpoint": self.checkpoint,
            "horizon": self.horizon,
            "actor_lr": self.actor_lr,
            "critic_lr": self.critic_lr,
            "critic_head_lr": self.critic_head_lr,
            "std_lr": self.std_lr,
            "initial_logstd": self.initial_logstd,
            "train_scope": self.train_scope,
            "noise_correlation": self.noise_correlation,
        }


def action_stats(checkpoint):
    stats, _ = processor_stats(
        checkpoint, "policy_postprocessor.json", "unnormalizer_processor"
    )
    return stats["action.mean"].numpy(), stats["action.std"].numpy()
