"""SB3 PPO with chunk durations, masked suffixes, and PAC-ACT constraints.

Collector/update structure adapted from Stable-Baselines3 2.7.1 (MIT):
https://github.com/DLR-RM/stable-baselines3
Reuse its policy distributions, buffer minibatching, callbacks, saving and
logging. Extensions are variable-duration GAE, primitive-step accounting,
BC-reference reward penalty and differentiable adjacent-policy KL penalty.
"""

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import DictRolloutBuffer
from stable_baselines3.common.utils import explained_variance, obs_as_tensor


def variable_gae(rewards, values, episode_starts, discounts, last_value, dones, lam):
    advantages = np.zeros_like(rewards)
    carry = np.zeros(rewards.shape[1], np.float32)
    for t in reversed(range(len(rewards))):
        live = 1.0 - (dones if t == len(rewards) - 1 else episode_starts[t + 1])
        next_value = last_value if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + discounts[t] * next_value * live - values[t]
        carry = delta + discounts[t] * lam * live * carry
        advantages[t] = carry
    return advantages, advantages + values


class ChunkBuffer(DictRolloutBuffer):
    def reset(self):
        super().reset()
        self.discounts = np.zeros((self.buffer_size, self.n_envs), np.float32)

    def compute_returns_and_advantage(self, last_values, dones):
        self.advantages, self.returns = variable_gae(
            self.rewards,
            self.values,
            self.episode_starts,
            self.discounts,
            last_values.detach().cpu().numpy().flatten(),
            dones,
            self.gae_lambda,
        )


def clip_policy_gradients(policy, limit, mode="global"):
    """Clip independent optimization branches without drowning the value loss.

    Global retains the historical/SB3 behavior. Separate uses one bound for
    the actor, one for the complete critic, and one for Gaussian log-std.
    """
    if mode == "global":
        return torch.nn.utils.clip_grad_norm_(
            policy.parameters(), limit, error_if_nonfinite=True
        )
    if mode != "separate":
        raise ValueError("Unknown gradient-clipping mode")
    groups = policy.optimizer.param_groups
    branches = (
        [
            groups[0]["params"],
            [*groups[1]["params"], *groups[2]["params"]],
            groups[3]["params"],
        ]
        if len(groups) == 4
        else [g["params"] for g in groups]
    )
    norms = [
        torch.nn.utils.clip_grad_norm_(branch, limit, error_if_nonfinite=True)
        for branch in branches
    ]
    return (
        torch.stack([n.to(next(policy.parameters()).device) for n in norms])
        .square()
        .sum()
        .sqrt()
    )


class ACTPPO(PPO):
    def __init__(
        self,
        *args,
        prior_coef=2.0,
        kl_coef=3.0,
        critic_warmup_updates=1,
        microbatch_size=1,
        gradient_clipping="global",
        **kwargs,
    ):
        self.prior_coef, self.kl_coef = prior_coef, kl_coef
        self.critic_warmup_updates = critic_warmup_updates
        self.microbatch_size = microbatch_size
        self.gradient_clipping = gradient_clipping
        self.completed_updates = 0
        self.total_actor_optimizer_steps = 0
        super().__init__(*args, rollout_buffer_class=ChunkBuffer, **kwargs)

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        assert self._last_obs is not None
        self.policy.set_training_mode(False)
        rollout_buffer.reset()
        if not hasattr(self, "episode_returns"):
            self.episode_returns = np.zeros(env.num_envs)
            self.episode_lengths = np.zeros(env.num_envs, dtype=int)
        # A resumed run starts a new simulator episode, not the saved partial one.
        self.episode_returns[self._last_episode_starts] = 0
        self.episode_lengths[self._last_episode_starts] = 0
        reward_terms = {
            k: 0.0
            for k in (
                "task_reward",
                "shaping_reward",
                "smoothness_penalty",
                "jerk_penalty",
                "command_jerk_energy",
                "prior_penalty",
            )
        }
        prior_sum, coordinate_count, tick_count = 0.0, 0, 0
        callback.on_rollout_start()
        for _ in range(n_rollout_steps):
            with torch.no_grad():
                batch = obs_as_tensor(self._last_obs, self.device)
                distribution = self.policy.get_distribution(batch)
                means = distribution.distribution.mean
                actions_tensor = distribution.get_actions()
                values = self.policy.predict_values(batch)
                reference = self.policy.mean(batch, reference=True)
                element_logprobs = distribution.distribution.log_prob(actions_tensor)
            actions = actions_tensor.cpu().numpy()
            new_obs, rewards, dones, infos = env.step(actions)
            durations = np.asarray([i["primitive_steps"] for i in infos])
            self.num_timesteps += int(durations.sum())
            mask = np.arange(actions.shape[1])[None] < durations[:, None] * 6
            masked_obs = dict(self._last_obs, action_mask=mask.astype(np.float32))
            mask_tensor = torch.as_tensor(mask, device=self.device)
            log_probs = (element_logprobs * mask_tensor).sum(-1)
            prior = (((means - reference) ** 2) * mask_tensor).sum(-1).cpu().numpy()
            rewards = rewards - self.prior_coef * prior
            prior_sum += float(prior.sum())
            coordinate_count += int(mask.sum())
            tick_count += int(durations.sum())
            for key in reward_terms.keys() - {"prior_penalty"}:
                reward_terms[key] += sum(float(info.get(key, 0.0)) for info in infos)
            reward_terms["prior_penalty"] += float(self.prior_coef * prior.sum())
            self.episode_returns += rewards
            self.episode_lengths += durations
            discounts = np.asarray([i["discount"] for i in infos], np.float32)
            for idx, done in enumerate(dones):
                infos[idx]["prior_distance"] = float(prior[idx])
                if done:
                    infos[idx]["episode"] = dict(
                        r=float(self.episode_returns[idx]),
                        l=int(self.episode_lengths[idx]),
                    )
                    self.episode_returns[idx] = 0
                    self.episode_lengths[idx] = 0
                if done and infos[idx].get("TimeLimit.truncated", False):
                    terminal = self.policy.obs_to_tensor(
                        infos[idx]["terminal_observation"]
                    )[0]
                    with torch.no_grad():
                        rewards[idx] += (
                            discounts[idx] * self.policy.predict_values(terminal).item()
                        )
            self._update_info_buffer(infos, dones)
            rollout_buffer.discounts[rollout_buffer.pos] = discounts
            rollout_buffer.add(
                masked_obs,
                actions,
                rewards,
                self._last_episode_starts,
                values,
                log_probs,
            )
            self._last_obs, self._last_episode_starts = new_obs, dones
            callback.update_locals(locals())
            if not callback.on_step():
                return False
        with torch.no_grad():
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))
        rollout_buffer.compute_returns_and_advantage(values, dones)
        callback.update_locals(locals())
        for key, value in reward_terms.items():
            self.logger.record(
                "rollout/" + key + "_per_tick", value / max(tick_count, 1)
            )
        self.logger.record(
            "rollout/reference_mean_rms", np.sqrt(prior_sum / max(coordinate_count, 1))
        )
        callback.on_rollout_end()
        return True

    def _update_learning_rate(self, optimizers):
        self.policy.optimizer.param_groups[0]["lr"] = self.policy.actor_lr
        self.policy.optimizer.param_groups[1]["lr"] = self.policy.critic_lr
        if len(self.policy.optimizer.param_groups) > 2:
            self.policy.optimizer.param_groups[2]["lr"] = self.policy.critic_head_lr
        if len(self.policy.optimizer.param_groups) > 3:
            self.policy.optimizer.param_groups[3]["lr"] = self.policy.std_lr

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        warmup = self.completed_updates < self.critic_warmup_updates
        metrics = {
            k: []
            for k in (
                "policy_loss",
                "value_loss",
                "approx_kl",
                "clip_fraction",
                "entropy",
                "grad_norm",
            )
        }
        stop = False
        accepted_steps = 0
        for _ in range(self.n_epochs):
            for full in self.rollout_buffer.get(self.batch_size):
                advantages = full.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (
                        advantages.std() + 1e-8
                    )
                self.policy.optimizer.zero_grad(set_to_none=True)
                group_kls = []
                for start in range(0, len(advantages), self.microbatch_size):
                    sl = slice(start, start + self.microbatch_size)
                    obs = {k: v[sl] for k, v in full.observations.items()}
                    scale = len(advantages[sl]) / len(advantages)
                    if warmup:
                        values = self.policy.predict_values(obs).flatten()
                        value_loss = (values - full.returns[sl]).square().mean()
                        loss = self.vf_coef * value_loss
                    else:
                        values, log_prob, entropy, _ = (
                            self.policy.evaluate_actions_with_mean(
                                obs, full.actions[sl]
                            )
                        )
                        log_ratio = log_prob.float() - full.old_log_prob[sl].float()
                        ratio = log_ratio.exp()
                        kl = (ratio - 1 - log_ratio).mean()
                        if not torch.isfinite(kl):
                            raise FloatingPointError("Nonfinite PPO KL")
                        group_kls.append((kl.item(), scale))
                        policy_loss = -torch.minimum(
                            advantages[sl] * ratio,
                            advantages[sl] * ratio.clamp(1 - clip, 1 + clip),
                        ).mean()
                        value_loss = (
                            (values.flatten() - full.returns[sl]).square().mean()
                        )
                        loss = (
                            policy_loss
                            + self.vf_coef * value_loss
                            - self.ent_coef * entropy.mean()
                            + self.kl_coef * kl
                        )
                        for k, v in dict(
                            policy_loss=policy_loss,
                            approx_kl=kl,
                            clip_fraction=((ratio - 1).abs() > clip).float().mean(),
                            entropy=entropy.mean(),
                        ).items():
                            metrics[k].append(v.item())
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite ACT/PPO loss")
                    (loss * scale).backward()
                    metrics["value_loss"].append(value_loss.item())
                if (
                    group_kls
                    and sum(k * w for k, w in group_kls) > 1.5 * self.target_kl
                ):
                    self.policy.optimizer.zero_grad(set_to_none=True)
                    stop = True
                    break
                norm = clip_policy_gradients(
                    self.policy, self.max_grad_norm, self.gradient_clipping
                )
                metrics["grad_norm"].append(norm.item())
                self.policy.optimizer.step()
                accepted_steps += 1
                if not warmup:
                    self.total_actor_optimizer_steps += 1
                with torch.no_grad():
                    self.policy.log_std.clamp_(-8, -1)
            self._n_updates += 1
            if stop:
                break
        self.completed_updates += 1
        for k, values in metrics.items():
            if values:
                self.logger.record("train/" + k, float(np.mean(values)))
        self.logger.record("train/optimizer_steps", accepted_steps)
        self.logger.record(
            "train/actor_optimizer_steps_total", self.total_actor_optimizer_steps
        )
        self.logger.record("train/std_min", self.policy.log_std.exp().min().item())
        self.logger.record("train/std_max", self.policy.log_std.exp().max().item())
        self.logger.record("train/critic_warmup", int(warmup))
        self.logger.record("train/kl_early_stop", int(stop))
        self.logger.record("train/std", self.policy.log_std.exp().mean().item())
        self.logger.record(
            "train/explained_variance",
            explained_variance(
                self.rollout_buffer.values.flatten(),
                self.rollout_buffer.returns.flatten(),
            ),
        )
        self.logger.record("train/n_updates", self._n_updates)
        self.logger.dump(self.num_timesteps)
        if getattr(self, "after_update", None) is not None:
            self.after_update(self)

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), "after_update"]
