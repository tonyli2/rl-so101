"""Fit the privileged student critic to offline discounted milestone returns."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from learning.student_policy import StudentCritic


def read_targets(targets):
    with np.load(targets) as archive:
        state = torch.from_numpy(archive["state"])
        labels = torch.from_numpy(archive["returns"])
        episodes = archive["source_uuid"]
        names = archive["feature_groups"].tolist()
        gamma = float(archive["gamma"])
        outcomes = (
            archive["outcome"]
            if "outcome" in archive
            else np.repeat("success", len(state))
        )
        families = archive["start_family"] if "start_family" in archive else episodes
    assert state.ndim == 2 and len(state) and labels.shape == (len(state),)
    assert episodes.shape == families.shape == outcomes.shape == (len(state),)
    assert torch.isfinite(state).all() and torch.isfinite(labels).all()
    return state, labels, episodes, families, outcomes, names, gamma


def train(targets, output, steps=2000, teacher_targets=None):
    started = time.monotonic()
    torch.manual_seed(1000)
    torch.set_num_threads(2)
    state, labels, episodes, families, outcomes, names, gamma = read_targets(targets)
    held_families = []
    if teacher_targets is not None:
        (
            teacher_state,
            teacher_labels,
            teacher_ids,
            teacher_families,
            teacher_outcomes,
            teacher_names,
            teacher_gamma,
        ) = read_targets(teacher_targets)
        if (names, gamma) != (teacher_names, teacher_gamma) or np.intersect1d(
            episodes, teacher_ids
        ).size:
            raise ValueError("Human and teacher critic target contracts differ")
        rng = np.random.default_rng(1000)
        # Human and ACT attempts derived from the same human start stay together.
        families = np.concatenate((families, teacher_families))
        state = torch.cat((state, teacher_state))
        labels = torch.cat((labels, teacher_labels))
        episodes = np.concatenate((episodes, teacher_ids))
        outcomes = np.concatenate((outcomes, teacher_outcomes))
        unique = np.unique(families)
        kinds = set(outcomes)
        possible = {
            kind for kind in kinds if np.unique(families[outcomes == kind]).size > 1
        }
        for _ in range(128):
            candidate = rng.permutation(unique)[: max(1, len(unique) // 5)]
            mask = np.isin(families, candidate)
            if set(outcomes[~mask]) == kinds:
                held_families = candidate
                if possible <= set(outcomes[mask]):
                    break
        if not len(held_families):
            raise ValueError(
                "Could not split critic start families while preserving every training outcome"
            )
    held = np.isin(families, held_families)
    held_state, held_labels, held_outcomes = state[held], labels[held], outcomes[held]
    state, labels = state[~held], labels[~held]
    sampling_weights = None
    if teacher_targets is not None:
        # A collision can end after two ticks; uniform frame draws rarely see it.
        _, group, counts = np.unique(
            outcomes[~held], return_inverse=True, return_counts=True
        )
        sampling_weights = torch.from_numpy(
            0.5 / len(state) + 0.5 / (len(counts) * counts[group])
        )
    validation_masks = [held_outcomes == kind for kind in np.unique(held_outcomes)]
    critic = StudentCritic(state.mean(0), state.std(0, unbiased=False))
    optimizer = torch.optim.AdamW(critic.parameters(), lr=3e-4)
    output.mkdir(parents=True, exist_ok=False)
    best_step, best_mse = steps, float("inf")
    for step in range(1, steps + 1):
        index = (
            torch.randint(len(state), (256,))
            if sampling_weights is None
            else torch.multinomial(sampling_weights, 256, replacement=True)
        )
        loss = F.mse_loss(critic(state[index]), labels[index])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if len(held_state) and (step % 100 == 0 or step == steps):
            with torch.inference_mode():
                error = (critic(held_state) - held_labels).square()
                mse = (
                    torch.stack([error[mask].mean() for mask in validation_masks])
                    .mean()
                    .item()
                )
            if mse < best_mse:
                best_mse, best_step = mse, step
                torch.save(critic.state_dict(), output / "critic.pt")
    if len(held_state):
        critic.load_state_dict(torch.load(output / "critic.pt", weights_only=True))
    else:
        torch.save(critic.state_dict(), output / "critic.pt")
    with torch.inference_mode():
        mse = F.mse_loss(critic(state), labels).item()
    report = {
        "steps": steps,
        "examples": len(state),
        "source_episodes": int(np.unique(episodes[~held]).size),
        "gamma": gamma,
        "feature_groups": names,
        "train_mse": mse,
        "elapsed_seconds": time.monotonic() - started,
    }
    if len(held_state):
        with torch.inference_mode():
            prediction = critic(held_state)
        by_outcome = {}
        for outcome in np.unique(held_outcomes):
            mask = held_outcomes == outcome
            target = held_labels[mask]
            estimate = prediction[mask]
            by_outcome[str(outcome)] = {
                "episodes": int(np.unique(episodes[held][mask]).size),
                "examples": len(target),
                "mse": F.mse_loss(estimate, target).item(),
                "mean_return": target.mean().item(),
                "mean_estimate": estimate.mean().item(),
            }
        report.update(
            selected_step=best_step,
            held_out_episode_ids=sorted(np.unique(episodes[held])),
            held_out_start_families=sorted(held_families),
            held_out_mse=F.mse_loss(prediction, held_labels).item(),
            held_out_outcome_balanced_mse=best_mse,
            held_out_mean_baseline_mse=F.mse_loss(
                labels.mean().expand_as(held_labels), held_labels
            ).item(),
            held_out_by_outcome=by_outcome,
            sampling="50% frame-uniform, 50% outcome-balanced",
        )
    assert np.isfinite(mse)
    (output / "config.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--teacher-targets", type=Path)
    args = parser.parse_args()
    train(args.targets, args.output, args.steps, args.teacher_targets)


if __name__ == "__main__":
    main()
