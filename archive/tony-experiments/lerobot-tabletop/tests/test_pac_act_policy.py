"""Servo-coordinate tests independent of large pretrained model construction."""

import math
import unittest

import torch
from learning.pac_act_policy import normalized_to_servo, servo_to_command_units


class ServoCoordinatesTests(unittest.TestCase):
    def test_roundtrip_and_gripper_units(self):
        limits = (-0.2, 1.4)
        mean = torch.tensor([10.0, 20.0, -30.0, 40.0, -50.0, 25.0], dtype=torch.float64)
        std = torch.tensor([20.0, 30.0, 40.0, 20.0, 10.0, 15.0], dtype=torch.float64)
        normalized = torch.arange(12, dtype=torch.float64).reshape(2, 6) / 10
        servo = normalized_to_servo(normalized, mean, std, limits)
        expected = normalized * (std + 1e-8) + mean
        torch.testing.assert_close(servo_to_command_units(servo, limits), expected)
        torch.testing.assert_close(servo[:, :5], expected[:, :5] * math.pi / 180)
        torch.testing.assert_close(
            servo[:, 5], limits[0] + expected[:, 5] / 100 * (limits[1] - limits[0])
        )

    def test_coordinate_conversion_preserves_actor_gradients(self):
        action = torch.zeros(2, 8, 6, requires_grad=True)
        std = torch.arange(1, 7).float()
        normalized_to_servo(action, torch.zeros(6), std, (0.0, 1.0)).sum().backward()
        expected = (std + 1e-8) * torch.tensor([math.pi / 180] * 5 + [0.01])
        torch.testing.assert_close(action.grad, expected.expand_as(action))


if __name__ == "__main__":
    unittest.main()
