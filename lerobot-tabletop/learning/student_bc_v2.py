"""Shuffled-epoch Gaussian BC for the keypoint student."""

import hashlib
import json
import mmap
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from learning.student_actions import RELATIVE
from learning.student_policy import StudentActor


class PackedRGBExamples(Dataset):
    """Warm compressed frames in the file cache before shuffled batch reads."""

    def __init__(self, directory, image_size):
        self.shape = len(StudentActor.camera_keys), 3, *image_size
        self.frame_bytes = int(np.prod(self.shape))
        self.codec = pa.Codec("zstd")
        rgb_path = directory / "rgb.zstd"
        with np.load(directory / "rows.npz", allow_pickle=False) as rows:
            self.offsets = rows["offsets"]
            self.joints = rows["joints"]
            self.actions = rows["actions"]
            self.validation = rows["validation"]
        count = len(self.actions)
        if (
            self.offsets.shape != (count + 1,)
            or self.offsets[0] != 0
            or self.offsets[-1] != rgb_path.stat().st_size
            or (np.diff(self.offsets) <= 0).any()
            or self.joints.shape != (count, 6)
            or self.actions.shape != (count, 6)
            or not np.isfinite(self.joints).all()
            or not np.isfinite(self.actions).all()
            or self.validation.shape != (count,)
            or self.validation.dtype != np.bool_
        ):
            raise ValueError("Invalid BC-v2 RGB index or labels")
        size_gib = self.offsets[-1] / 1024**3
        print(f"Warming the file cache for {size_gib:.2f} GiB of compressed RGB", flush=True)
        with rgb_path.open("rb") as stream:
            self.images = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        # Touch one byte per page in file order without copying the corpus into RAM.
        np.frombuffer(self.images, dtype=np.uint8)[::mmap.PAGESIZE].sum()
        if hasattr(self.images, "madvise"):
            self.images.madvise(mmap.MADV_RANDOM)
        print("Finished warming the RGB file cache", flush=True)

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, index):
        first, last = self.offsets[index : index + 2]
        raw = self.codec.decompress(
            memoryview(self.images)[first:last], self.frame_bytes
        )
        rgb = np.frombuffer(raw, dtype=np.uint8).reshape(self.shape).copy()
        return rgb, self.joints[index], self.actions[index]


def random_shift(images, pad=4):
    """Replica-pad then crop a uniformly shifted window independently per frame."""
    n, c, h, w = images.shape
    kwargs = {"device": images.device}
    padded = F.pad(images.float(), (pad,) * 4, mode="replicate")
    dx = torch.randint(2 * pad + 1, (n, 1), **kwargs)
    dy = torch.randint(2 * pad + 1, (n, 1), **kwargs)
    y = torch.arange(h, **kwargs) + dy
    x = torch.arange(w, **kwargs) + dx
    return padded[
        torch.arange(n, **kwargs)[:, None, None, None],
        torch.arange(c, **kwargs)[None, :, None, None],
        y[:, None, :, None],
        x[:, None, None, :],
    ].to(images.dtype)


def train(
    bundle,
    teacher_root,
    data_root,
    output,
    *,
    epochs=None,
    steps=None,
    save_steps=None,
    stop_after=None,
    relative_selection=None,
    resume=False,
    batch_size,
    device,
    rollout_suite=None,
):
    if (
        (epochs is None) == (steps is None)
        or min(value for value in (epochs, steps, batch_size) if value is not None) < 1
    ):
        raise ValueError("Choose a positive epoch or update budget and batch size")
    manifest = json.loads((data_root / "manifest.json").read_text())
    image_size = tuple(manifest["image_size"])
    if (
        manifest["format"] != "student-bc-v2-rgb-v1"
        or image_size != StudentActor.keypoint_image_size
        or manifest["human_export_sha256"]
        != hashlib.sha256((bundle / "export.json").read_bytes()).hexdigest()
        or manifest["teacher_export_sha256"]
        != hashlib.sha256((teacher_root / "export.json").read_bytes()).hexdigest()
    ):
        raise ValueError("BC-v2 images do not match the request or source exports")
    data = PackedRGBExamples(data_root, image_size)
    train_indices = np.flatnonzero(~data.validation)
    val_indices = np.flatnonzero(data.validation)
    expected_train = sum(
        sum(manifest["counts"][g]["frames"].values()) for g in ("human", "ACT")
    )
    if (
        len(train_indices) != expected_train
        or len(val_indices) != manifest["counts"]["validation"]["frames"]["clean"]
        or len(val_indices) == 0
        or len(train_indices) < batch_size
    ):
        raise ValueError(
            "BC-v2 train/validation counts do not match the manifest or batch size"
        )
    normalizers = manifest["normalization"]
    curation = None
    if relative_selection is not None:
        curation = json.loads(relative_selection.with_suffix(".json").read_text())
        with np.load(relative_selection, allow_pickle=False) as selected:
            keep, scale = selected["keep"], selected["scale"]
        if (
            curation["selection_sha256"] != hashlib.sha256(relative_selection.read_bytes()).hexdigest()
            or curation["pack_rows_sha256"] != hashlib.sha256((data_root / "rows.npz").read_bytes()).hexdigest()
            or keep.dtype != np.bool_ or keep.shape != data.validation.shape
            or not keep[val_indices].all()
            or scale.shape != (6,) or not np.isfinite(scale).all() or (scale <= 0).any()
        ):
            raise ValueError("Relative labels must use the matching archive selection and a positive scale")
        train_indices = train_indices[keep[train_indices]]
        if len(train_indices) != curation["kept_training_rows"] or len(train_indices) < batch_size:
            raise ValueError("Relative training rows disagree with the curation report")
        normalizers = {
            **normalizers,
            "action_type": RELATIVE,
            "action": {"mean": [0.0] * 6, "std": scale.tolist()},
        }
    cuda = device == "cuda"
    torch.set_num_threads(4)
    torch.manual_seed(0)
    steps_per_epoch = len(train_indices) // batch_size
    steps = epochs * steps_per_epoch if steps is None else steps
    save_steps = sorted(set(save_steps or ()) | {steps})
    end_step = steps if stop_after is None else stop_after
    if not 0 < end_step <= steps or not all(0 < step <= steps for step in save_steps):
        raise ValueError("Checkpoint updates must be within the training budget")
    checkpoints = sorted({step for step in save_steps if step <= end_step} | {end_step})
    val_loader = DataLoader(
        Subset(data, val_indices), batch_size=batch_size, pin_memory=cuda
    )
    actor = StudentActor(normalizers, pretrained=True, head_type="keypoints").to(device)
    optimizer = torch.optim.Adam(
        (p for p in actor.parameters() if p.requires_grad),
        lr=3e-4,
        weight_decay=1e-5,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    refit = manifest.get("wrist_camera_refit")
    suite_digest = None
    if rollout_suite is not None:
        suite_manifest = rollout_suite / "manifest.json"
        scene = json.loads(suite_manifest.read_text())
        suite_refit = scene.get("wrist_camera_refit")
        if bool(refit) != bool(suite_refit) or (
            refit and any(suite_refit.get(key) != value for key, value in refit.items())
        ):
            raise ValueError("BC images and rollout suite use different wrist poses")
        suite_digest = hashlib.sha256(suite_manifest.read_bytes()).hexdigest()
    config = {
        "head_type": actor.head_type,
        "image_size": image_size,
        "camera_keys": actor.camera_keys,
        "action": actor.action_type,
        "hz": 30,
        "recipe": "keypoint Gaussian behavior cloning",
        "seed": 0,
        "epochs": steps / steps_per_epoch,
        "steps": steps,
        "steps_per_epoch": steps_per_epoch,
        "batch_size": batch_size,
        "train_frames": len(train_indices),
        "validation_frames": len(val_indices),
        "sampling": "uniform shuffle without replacement per epoch, drop final incomplete batch",
        "image_shift_pixels": 4,
        "loss": "Gaussian negative log likelihood",
        "optimizer": "Adam, weight decay 1e-5, cosine annealing from 3e-4, gradient norm cap 1",
        "dataset": str(data_root),
        "export": manifest,
        "save_steps": save_steps,
        "rollout_suite_sha256": suite_digest,
        "wrist_camera_refit": refit,
    }
    if curation is not None:
        config["curation"] = curation
    config_text = json.dumps(config, indent=2) + "\n"
    latest = output / "training-state.pt"
    start_step = 0
    if resume:
        if (output / "config.json").read_text() != config_text:
            raise ValueError("Cannot resume with a different BC configuration")
        checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
        actor.load_state_dict(checkpoint["actor"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        schedule.load_state_dict(checkpoint["scheduler"])
        torch.set_rng_state(checkpoint["rng"])
        if cuda:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        start_step = checkpoint["step"]
        if start_step > end_step:
            raise ValueError("Requested stopping point precedes the saved training state")
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "config.json").write_text(config_text)
        (output / "normalization.json").write_text(json.dumps(normalizers, indent=2) + "\n")

    def losses(batch, *, augment=False, verify_labels=False):
        rgb, joints, action = (value.to(device, non_blocking=cuda) for value in batch)
        observation = {
            key: random_shift(rgb[:, view]) if augment else rgb[:, view]
            for view, key in enumerate(actor.camera_keys)
        }
        observation["observation.state"] = joints
        distribution = actor.distribution(observation)
        if actor.action_type == RELATIVE:
            unbounded = (action - joints) / actor.action_std
            labels = unbounded.clamp(-1, 1)
            if verify_labels:
                reconstructed = actor.command(labels, joints)
                within = unbounded.abs() <= 1
                if not within.any():
                    raise ValueError("First relative batch has no unclipped components")
                torch.testing.assert_close(reconstructed[within], action[within], atol=2e-5, rtol=0)
                low, high = actor.joints_mean - actor.joints_std, actor.joints_mean + actor.joints_std
                torch.testing.assert_close(
                    actor.command(torch.zeros_like(labels), joints), joints.clamp(low, high)
                )
        else:
            labels = (action - actor.action_mean) / actor.action_std
        return -distribution.log_prob(labels).mean(), F.mse_loss(
            distribution.mean, labels
        )

    def save_state(step):
        temp = latest.with_suffix(".tmp")
        torch.save(
            {
                "actor": actor.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": schedule.state_dict(),
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if cuda else None,
                "step": step,
            },
            temp,
        )
        temp.replace(latest)

    def save_actor(step):
        checkpoint = output / f"actor-{step:06d}.pt"
        temp = checkpoint.with_suffix(".tmp")
        torch.save(actor.state_dict(), temp)
        temp.replace(checkpoint)

    if not resume:
        save_state(0)
    started = time.monotonic()
    step = start_step
    while step < end_step:
        epoch, offset = divmod(step, steps_per_epoch)
        shuffle = np.random.default_rng(epoch).permutation(train_indices)
        selected = shuffle[offset * batch_size : steps_per_epoch * batch_size]
        train_loader = DataLoader(
            Subset(data, selected),
            batch_size=batch_size,
            pin_memory=cuda,
            generator=torch.Generator().manual_seed(epoch),
        )
        actor.train()
        total_loss = 0.0
        batches = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            verify_labels = curation is not None and step == 0
            nll, _ = losses(batch, augment=True, verify_labels=verify_labels)
            if not torch.isfinite(nll):
                raise ValueError("Non-finite BC-v2 likelihood loss")
            nll.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                actor.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            if verify_labels:
                report = {
                    "update": 1, "round_trip_verified": True, "zero_delta_verified": True,
                    "loss": nll.item(), "gradient_norm": grad_norm.item(),
                }
                (output / "first-update.json").write_text(json.dumps(report, indent=2) + "\n")
                print(json.dumps(report), flush=True)
            schedule.step()
            total_loss += nll.item()
            step += 1
            batches += 1
            if step in checkpoints:
                save_actor(step)
            if step % 2500 == 0 or step in checkpoints:
                save_state(step)
            if step == start_step + 10 or step % 500 == 0:
                print(
                    json.dumps(
                        {
                            "step": step,
                            "steps": steps,
                            "updates_per_second": (step - start_step)
                            / (time.monotonic() - started),
                        }
                    ),
                    flush=True,
                )
            if step == end_step:
                break
        actor.eval()
        with torch.inference_mode():
            validation = np.zeros(2)
            for batch in val_loader:
                validation += np.array([value.item() for value in losses(batch)]) * len(
                    batch[-1]
                )
            validation /= len(val_indices)
        info = {
            "epoch": epoch + 1,
            "step": step,
            "train_nll": total_loss / batches,
            "imitation_nll": validation[0],
            "imitation_mse": validation[1],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        print(json.dumps(info), flush=True)
        with (output / "validation.jsonl").open("a") as log:
            log.write(json.dumps(info) + "\n")

    if end_step == steps:
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": schedule.state_dict(),
                "step": end_step,
            },
            output / "final-optimizer.pt",
        )
    if rollout_suite is not None:
        from evaluate_student import evaluate

        for step in checkpoints:
            checkpoint = output / f"actor-{step:06d}.pt"
            results = output / f"validation-{step:06d}"
            if not (results / "summary.json").is_file():
                with TemporaryDirectory(prefix=".validation-", dir=output) as work:
                    stage = Path(work) / results.name
                    evaluate(checkpoint, rollout_suite, stage)
                    stage.rename(results)
    return config
