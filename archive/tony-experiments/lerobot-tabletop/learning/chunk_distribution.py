"""Full-rank, temporally correlated exploration within an action chunk.

This adapter exposes conditional log-density terms in time-major joint order.
Their sum is the joint Gaussian log density; an executed-prefix sum is its
correct marginal log density. They are not independent marginal densities.
Correlation restarts at every chunk. A zero correlation uses Torch's original
Normal implementation exactly.
"""

import math

import torch
from torch.distributions import Normal


class ChunkGaussian:
    def __init__(self, mean, std, correlation=0.0, joints=6):
        if not math.isfinite(correlation) or not 0 <= correlation < 1:
            raise ValueError("Noise correlation must lie in [0, 1)")
        if not isinstance(joints, int) or joints < 1 or mean.shape[-1] % joints:
            raise ValueError("Action width must be a multiple of joint count")
        self.normal = Normal(mean, std)
        self.mean, self.stddev = self.normal.loc, self.normal.scale
        self.correlation, self.joints = float(correlation), joints
        self.innovation_scale = math.sqrt(1 - correlation**2)

    def rsample(self, sample_shape=torch.Size()):
        if self.correlation == 0:
            return self.normal.rsample(sample_shape)
        sample_shape = torch.Size(sample_shape)
        noise = torch.randn(
            sample_shape + self.mean.shape,
            device=self.mean.device,
            dtype=self.mean.dtype,
        ).reshape(*sample_shape, *self.mean.shape[:-1], -1, self.joints)
        states = [noise[..., 0, :]]
        for t in range(1, noise.shape[-2]):
            states.append(
                self.correlation * states[-1] + self.innovation_scale * noise[..., t, :]
            )
        return self.mean + self.stddev * torch.stack(states, dim=-2).flatten(-2)

    def sample(self, sample_shape=torch.Size()):
        with torch.no_grad():
            return self.rsample(sample_shape)

    def log_prob(self, value):
        if self.correlation == 0:
            return self.normal.log_prob(value)
        residual = (value - self.mean) / self.stddev
        residual = residual.reshape(*residual.shape[:-1], -1, self.joints)
        whitened = torch.cat(
            (
                residual[..., :1, :],
                (residual[..., 1:, :] - self.correlation * residual[..., :-1, :])
                / self.innovation_scale,
            ),
            dim=-2,
        )
        terms = -0.5 * whitened.square() - 0.5 * math.log(2 * math.pi)
        correction = torch.zeros_like(terms)
        correction[..., 1:, :] = math.log(self.innovation_scale)
        return (terms - correction).flatten(-2) - self.stddev.log()

    def entropy(self):
        terms = (
            self.normal.entropy()
            .reshape(*self.mean.shape[:-1], -1, self.joints)
            .clone()
        )
        if self.correlation:
            terms[..., 1:, :] += math.log(self.innovation_scale)
        return terms.flatten(-2)
