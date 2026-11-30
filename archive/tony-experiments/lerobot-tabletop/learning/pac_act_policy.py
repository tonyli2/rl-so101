"""Paper-style ACT actor/visual critic in physical servo-angle coordinates.

Reuses the existing LeRobot checkpoint adapter. No privileged critic fusion,
decoder-only freezing, or correlated exploration. Single-observation forwards
keep collection and optimization on the same numerical inference path.
"""

import math

import torch
from torch import nn

from learning.act_ppo_policy import ACTChunkPolicy


def normalized_to_servo(actions, mean, std, gripper_limits):
    """Checkpoint-normalized (...,6) actions -> six servo radians."""
    targets = actions * (std + 1e-8) + mean
    scale = targets.new_tensor(
        [math.pi / 180] * 5 + [(gripper_limits[1] - gripper_limits[0]) / 100]
    )
    offset = targets.new_tensor([0.0] * 5 + [gripper_limits[0]])
    return targets * scale + offset


def servo_to_command_units(actions, gripper_limits):
    """Servo radians -> original five degrees / gripper-percent interface."""
    scale = actions.new_tensor(
        [180 / math.pi] * 5 + [100 / (gripper_limits[1] - gripper_limits[0])]
    )
    offset = actions.new_tensor(
        [0.0] * 5 + [-gripper_limits[0] * 100 / (gripper_limits[1] - gripper_limits[0])]
    )
    return actions * scale + offset


class PaperACTPolicy(ACTChunkPolicy):
    def __init__(self, *args, gripper_limits, **kwargs):
        self.gripper_limits = tuple(float(x) for x in gripper_limits)
        if (
            len(self.gripper_limits) != 2
            or not all(math.isfinite(x) for x in self.gripper_limits)
            or self.gripper_limits[1] <= self.gripper_limits[0]
        ):
            raise ValueError("Finite increasing gripper servo limits required")
        if kwargs.get("train_scope", "all") != "all" or kwargs.get(
            "noise_correlation", 0
        ):
            raise ValueError("Paper baseline trains the full actor with diagonal noise")
        for key, value in dict(
            actor_lr=1e-6,
            std_lr=1e-6,
            critic_lr=1e-5,
            critic_head_lr=1e-5,
            initial_logstd=-5.5,
        ).items():
            kwargs.setdefault(key, value)
        self.action_coordinates = "servo_radians"
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        # The paper's critic consumes only the copied multimodal encoder output.
        # The unused Dict-space privileged key is never read by either network.
        del self.privileged_net
        self.value_net = nn.Sequential(
            nn.Linear(self.actor.config.dim_model, 256), nn.ReLU(), nn.Linear(256, 1)
        )
        self.optimizer = torch.optim.Adam(
            [
                {
                    "params": [p for p in self.actor.parameters() if p.requires_grad],
                    "lr": self.actor_lr,
                },
                {"params": self.critic_encoder.parameters(), "lr": self.critic_lr},
                {"params": self.value_net.parameters(), "lr": self.critic_head_lr},
                {"params": [self.log_std], "lr": self.std_lr},
            ],
            eps=1e-5,
        )

    def mean(self, obs, reference=False):
        count = obs["agent_pos"].shape[0]
        if count > 1:
            return torch.cat(
                [
                    self.mean(
                        {k: v[i : i + 1] for k, v in obs.items()}, reference=reference
                    )
                    for i in range(count)
                ]
            )
        normalized = super().mean(obs, reference=reference).reshape(-1, self.horizon, 6)
        return normalized_to_servo(
            normalized, self.action_mean, self.action_std, self.gripper_limits
        ).reshape(-1, self.horizon * 6)

    def predict_values(self, obs):
        count = obs["agent_pos"].shape[0]
        if count > 1:
            return torch.cat(
                [
                    self.predict_values({k: v[i : i + 1] for k, v in obs.items()})
                    for i in range(count)
                ]
            )
        return self.value_net(self.encoder_features(self.batch(obs)))

    def set_training_mode(self, mode):
        self.training = mode
        self.actor.eval()
        self.reference.eval()
        self.critic_encoder.eval()
        self.value_net.train(mode)

    def _get_constructor_parameters(self):
        return {
            **super()._get_constructor_parameters(),
            "gripper_limits": self.gripper_limits,
        }
