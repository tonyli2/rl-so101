"""ResiP-style residual model using SB3's tested PPO implementation.

Architecture/init follow ankile/robust-rearrangement (MIT), models/residual.py
and config/actor/residual_diffusion.yaml. No upstream source is vendored.
"""

import math

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn


class MinMax:
    """Fixed affine mapping; constant dimensions have unit half-range, not NaNs."""

    def __init__(self, low, high):
        low, high = np.asarray(low, float), np.asarray(high, float)
        if low.shape != high.shape or not np.isfinite([low, high]).all():
            raise ValueError("Invalid normalization bounds")
        if np.any(high < low):
            raise ValueError("Reversed normalization bounds")
        self.center = (low + high) / 2
        self.half_range = np.where(high - low > 1e-8, (high - low) / 2, 1.0)

    def normalize(self, value):
        return ((np.asarray(value) - self.center) / self.half_range).astype(np.float32)

    def denormalize(self, value):
        return np.asarray(value) * self.half_range + self.center

    def combine(self, baseline, residual, scale=0.1):
        # No residual clipping, no accumulation, no second mean offset.
        # Algebraically identical to addition in normalized space, but a zero
        # correction passes ACT through exactly instead of rounding its target.
        return np.asarray(baseline, dtype=np.float64) + (
            scale * self.half_range * np.asarray(residual, dtype=np.float64)
        )


class ResiPPolicy(ActorCriticPolicy):
    """Zero mean head, fixed Gaussian std, independent ReLU actor and critic."""

    def __init__(
        self, *args, critic_lr_ratio=5e-3 / 3e-4, initial_logstd=-1.0, **kwargs
    ):
        self.critic_lr_ratio = critic_lr_ratio
        self.initial_logstd = float(initial_logstd)
        if not np.isfinite(self.initial_logstd) or not -10 <= self.initial_logstd <= 1:
            raise ValueError("Exploration log std must be finite and between -10 and 1")
        kwargs.update(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            activation_fn=nn.ReLU,
            log_std_init=self.initial_logstd,
            ortho_init=False,
        )
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        for network in (self.mlp_extractor.policy_net, self.mlp_extractor.value_net):
            for layer in network:
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                    nn.init.zeros_(layer.bias)
        # Replace the unused bias with a fixed zero: same function as no bias.
        nn.init.zeros_(self.action_net.weight)
        nn.init.zeros_(self.action_net.bias)
        self.action_net.bias.requires_grad_(False)
        self.log_std.requires_grad_(False)
        nn.init.orthogonal_(self.value_net.weight, gain=0.25)
        nn.init.constant_(self.value_net.bias, 0.25)
        actor = list(self.mlp_extractor.policy_net.parameters()) + [
            self.action_net.weight
        ]
        critic = list(self.mlp_extractor.value_net.parameters()) + list(
            self.value_net.parameters()
        )
        rate = lr_schedule(1)
        # SB3 applies one schedule to all groups. The training LR callable below
        # restores this ratio immediately before every optimizer update.
        self.optimizer = self.optimizer_class(
            [
                {"params": actor, "lr": rate},
                {"params": critic, "lr": rate * self.critic_lr_ratio},
            ],
            lr=rate,
            **self.optimizer_kwargs,
        )

    def _get_constructor_parameters(self):
        return {
            **super()._get_constructor_parameters(),
            "critic_lr_ratio": self.critic_lr_ratio,
            "initial_logstd": self.initial_logstd,
        }


def cosine_lr(progress_remaining):
    return 3e-4 * 0.5 * (1 - math.cos(math.pi * progress_remaining))


class ResiPPPO(PPO):
    """Keep SB3 PPO loss/GAE/rollouts; customize only optimizer group LRs."""

    def _update_learning_rate(self, optimizers):
        actor_rate = float(self.lr_schedule(self._current_progress_remaining))
        self.logger.record("train/learning_rate", actor_rate)
        optimizer = self.policy.optimizer
        optimizer.param_groups[0]["lr"] = actor_rate
        optimizer.param_groups[1]["lr"] = actor_rate * self.policy.critic_lr_ratio
        self.logger.record(
            "train/critic_learning_rate", optimizer.param_groups[1]["lr"]
        )


def make_ppo(env, *, steps=2048, epochs=50, seed=0, device="cpu", init_logstd=-1.0):
    # One full rollout minibatch matches the released ResiP configuration.
    batch = steps * env.num_envs
    return ResiPPPO(
        ResiPPolicy,
        env,
        policy_kwargs={"initial_logstd": init_logstd},
        learning_rate=cosine_lr,
        n_steps=steps,
        batch_size=batch,
        n_epochs=epochs,
        gamma=0.999,
        gae_lambda=0.95,
        clip_range=0.2,
        clip_range_vf=None,
        normalize_advantage=True,
        ent_coef=0,
        vf_coef=1,
        max_grad_norm=1,
        target_kl=0.1,
        seed=seed,
        device=device,
        verbose=1,
    )


def parameter_digest(module):
    import hashlib

    digest = hashlib.sha256()
    for name, parameter in module.state_dict().items():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def assert_frozen(module):
    if module.training or any(p.requires_grad for p in module.parameters()):
        raise RuntimeError("ACT must be frozen and in evaluation mode")
    if any(p.grad is not None for p in module.parameters()):
        raise RuntimeError("ACT accumulated gradients")


@torch.inference_mode()
def mean_is_zero(policy, observation):
    distribution = policy.get_distribution(
        torch.as_tensor(observation, device=policy.device)
    )
    return bool(torch.all(distribution.distribution.mean == 0))
