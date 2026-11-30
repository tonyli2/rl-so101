"""Single-tick visual Gaussian actor and privileged value model for PPO."""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from learning.student_actions import ABSOLUTE, RELATIVE, relative_command


class SpatialKeypointHead(nn.Module):
    """Summarize each learned heatmap by its expected x/y and peak response."""

    def __init__(self, height=6, width=8, keypoints=32):
        super().__init__()
        self.heatmaps = nn.Conv2d(256, keypoints, 1)
        self.project = nn.Sequential(
            nn.Linear(keypoints * 3, 256), nn.ReLU(), nn.LayerNorm(256)
        )
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, height), torch.linspace(-1, 1, width), indexing="ij"
        )
        self.register_buffer(
            "grid", torch.stack((x, y), dim=-1).flatten(0, 1), persistent=False
        )

    def forward(self, features, log_temperature):
        heatmaps = self.heatmaps(features).flatten(2)
        weights = (heatmaps / log_temperature.exp()).softmax(dim=-1)
        coordinates = weights @ self.grid
        peaks = heatmaps.amax(dim=-1, keepdim=True)
        return self.project(torch.cat((coordinates, peaks), dim=-1).flatten(1))


class StudentActor(nn.Module):
    camera_keys = ("observation.images.overhead", "observation.images.wrist")
    image_size = (192, 256)
    keypoint_image_size = (96, 128)

    def __init__(self, stats, *, pretrained=False, head_type="flat"):
        super().__init__()
        if head_type not in ("flat", "keypoints"):
            raise ValueError(f"Unknown student visual head {head_type!r}")
        self.head_type = head_type
        self.action_type = stats.get("action_type", ABSOLUTE)
        if self.action_type not in (ABSOLUTE, RELATIVE):
            raise ValueError(f"Unknown student action mode: {self.action_type}")
        for key, prefix in (("observation.state", "joints"), ("action", "action")):
            self.register_buffer(
                f"{prefix}_mean", torch.as_tensor(stats[key]["mean"]).float()
            )
            self.register_buffer(
                f"{prefix}_std",
                torch.as_tensor(stats[key]["std"]).float().clamp_min(1e-6),
            )
        self.register_buffer(
            "rgb_mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "rgb_std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.encoder = nn.Sequential(*list(resnet18(weights=weights).children())[:-3])
        self.encoder.requires_grad_(False).eval()
        if head_type == "keypoints":
            self.image_size = self.keypoint_image_size
            self.views = nn.ModuleList(SpatialKeypointHead() for _ in self.camera_keys)
            self.log_temperature = nn.Parameter(torch.zeros(()))
            self.joints = nn.Sequential(
                nn.Linear(6, 128),
                nn.ReLU(),
                nn.Linear(128, 256),
                nn.ReLU(),
                nn.LayerNorm(256),
            )
            self.head = nn.Sequential(
                nn.Linear(768, 256),
                nn.Tanh(),
                nn.Linear(256, 256),
                nn.Tanh(),
                nn.Linear(256, 6),
            )
            for branch in (self.views, self.joints, self.head):
                for layer in branch.modules():
                    if isinstance(layer, (nn.Linear, nn.Conv2d)):
                        gain = 0.01 if layer is self.head[-1] else 2**0.5
                        nn.init.orthogonal_(layer.weight, gain=gain)
                        nn.init.zeros_(layer.bias)
            self.log_std = nn.Parameter(torch.full((6,), -1.0))
        else:
            self.views = nn.ModuleList(
                nn.Sequential(
                    nn.Conv2d(256, 16, 1),
                    nn.ReLU(),
                    nn.Flatten(),
                    nn.Linear(16 * 12 * 16, 128),
                    nn.LayerNorm(128),
                    nn.ReLU(),
                )
                for _ in self.camera_keys
            )
            self.joints = nn.Sequential(nn.Linear(6, 64), nn.LayerNorm(64), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(320, 256), nn.ReLU(), nn.Linear(256, 6))
            self.log_std = nn.Parameter(torch.full((6,), -2.5))

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def encode_images(self, observation):
        frames = torch.cat([observation[key] for key in self.camera_keys])
        frames = frames.float() / 255 if frames.dtype == torch.uint8 else frames.float()
        frames = F.interpolate(
            frames,
            self.image_size,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        with torch.no_grad():
            images = (frames - self.rgb_mean) / self.rgb_std
            if self.head_type == "keypoints":
                with torch.autocast(
                    "cuda", dtype=torch.float16, enabled=images.is_cuda
                ):
                    encoded = self.encoder(images).float()
            else:
                encoded = self.encoder(images)
        return encoded.chunk(len(self.camera_keys))

    def forward_features(self, encoded, joint_positions):
        if self.head_type == "keypoints":
            views = [
                head(view, self.log_temperature)
                for head, view in zip(self.views, encoded, strict=True)
            ]
        else:
            views = [head(view) for head, view in zip(self.views, encoded, strict=True)]
        state = (joint_positions - self.joints_mean) / self.joints_std
        return self.head(torch.cat([*views, self.joints(state)], dim=-1)).float()

    def forward(self, observation):
        return self.forward_features(
            self.encode_images(observation), observation["observation.state"]
        )

    def distribution(self, observation):
        gaussian = torch.distributions.Normal(self(observation), self.log_std.exp())
        return torch.distributions.Independent(gaussian, 1)

    def command(self, action, measured=None):
        if self.action_type == RELATIVE:
            if measured is None:
                raise ValueError("Relative actions require the measured joints")
            return relative_command(
                action, measured, self.action_std,
                self.joints_mean - self.joints_std,
                self.joints_mean + self.joints_std,
            )
        return action * self.action_std + self.action_mean


class StudentCritic(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean).float())
        self.register_buffer("std", torch.as_tensor(std).float().clamp_min(1e-4))
        self.value = nn.Sequential(
            nn.Linear(self.mean.numel(), 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, state):
        return self.value((state - self.mean) / self.std).squeeze(-1)
