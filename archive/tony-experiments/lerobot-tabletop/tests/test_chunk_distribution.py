"""Independent dense-Gaussian oracle for the sparse chunk likelihood adapter."""

import unittest

import torch
from learning.chunk_distribution import ChunkGaussian
from torch.distributions import MultivariateNormal, Normal


class ChunkGaussianTests(unittest.TestCase):
    def test_executed_prefix_probability_entropy_and_gradients(self):
        generator = torch.Generator().manual_seed(135)
        mean = torch.randn(
            18, dtype=torch.float64, generator=generator, requires_grad=True
        )
        logstd = torch.linspace(-3, -1, 18, dtype=torch.float64, requires_grad=True)
        rho = 0.9
        dist = ChunkGaussian(mean, logstd.exp(), rho)
        indices = torch.arange(3, dtype=torch.float64)
        temporal = rho ** (indices[:, None] - indices[None, :]).abs()
        correlation = torch.kron(temporal, torch.eye(6, dtype=torch.float64))
        covariance = correlation * logstd.exp()[:, None] * logstd.exp()[None, :]
        action = torch.randn(18, dtype=torch.float64, generator=generator)
        for width in (6, 12, 18):
            oracle = MultivariateNormal(
                mean[:width], covariance_matrix=covariance[:width, :width]
            )
            actual = dist.log_prob(action)[:width].sum()
            expected = oracle.log_prob(action[:width])
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
            torch.testing.assert_close(
                dist.entropy()[:width].sum(), oracle.entropy(), rtol=1e-10, atol=1e-10
            )
            a = torch.autograd.grad(actual, (mean, logstd), retain_graph=True)
            b = torch.autograd.grad(expected, (mean, logstd), retain_graph=True)
            for actual_grad, expected_grad in zip(a, b, strict=True):
                torch.testing.assert_close(
                    actual_grad, expected_grad, rtol=1e-10, atol=1e-10
                )
        changed = action.clone()
        changed[12:] += 100
        self.assertTrue(
            torch.equal(dist.log_prob(action)[:12], dist.log_prob(changed)[:12])
        )

    def test_zero_correlation_matches_original_normal_exactly(self):
        mean, std = torch.arange(12).float(), torch.linspace(0.1, 0.3, 12)
        dist, oracle = ChunkGaussian(mean, std), Normal(mean, std)
        action = mean + 0.1
        self.assertTrue(torch.equal(dist.log_prob(action), oracle.log_prob(action)))
        self.assertTrue(torch.equal(dist.entropy(), oracle.entropy()))
        torch.manual_seed(77)
        actual = dist.rsample()
        torch.manual_seed(77)
        self.assertTrue(torch.equal(actual, oracle.rsample()))

    def test_sampling_preserves_marginal_variance_and_temporal_correlation(self):
        torch.manual_seed(135)
        samples = (
            ChunkGaussian(torch.zeros(48), torch.ones(48), 0.9)
            .sample((40000,))
            .reshape(-1, 8, 6)
        )
        self.assertLess(float((samples.var(0) - 1).abs().max()), 0.035)
        self.assertLess(
            abs(float((samples[:, :-1] * samples[:, 1:]).mean()) - 0.9), 0.02
        )

    def test_reparameterized_samples_preserve_gradients(self):
        mean = torch.zeros(2, 12, requires_grad=True)
        logstd = torch.zeros(12, requires_grad=True)
        dist = ChunkGaussian(mean, logstd.exp(), 0.9)
        dist.rsample().sum().backward()
        torch.testing.assert_close(mean.grad, torch.ones_like(mean))
        self.assertTrue(torch.isfinite(logstd.grad).all())
        self.assertFalse(dist.sample().requires_grad)

    def test_action_broadcasting_keeps_batch_and_time_separate(self):
        means = torch.stack((torch.zeros(12), torch.ones(12)))
        action = torch.linspace(-0.1, 0.1, 12)
        actual = ChunkGaussian(means, torch.ones(12), 0.9).log_prob(action)
        expected = torch.stack(
            [
                ChunkGaussian(mean, torch.ones(12), 0.9).log_prob(action)
                for mean in means
            ]
        )
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
