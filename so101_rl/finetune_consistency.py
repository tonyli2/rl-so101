"""Real/sim consistency fine-tune: make the policy act on real frames as it does on the matching sim ones.

Teacher: a frozen copy of the bundle. Student: the same network with only the image heads trainable
(keypoint conv, projection, softmax temperature); the ImageNet backbones, the state branch, the actor
and the critic stay as they are, so this changes perception only.

  * real pairs (build_real_pairs.py): student(real frame, photometric jitter) -> teacher(paired sim
    frame), on the actor's mean action, plus a small feature term;
  * sim anchor: student(sim frame) -> teacher(same frame), on the pairs' sim frames and on fresh sim
    rollouts under the given randomization, so the sim behaviour is kept.

Cases are split by run: every --holdout-every-th case is held out. The check is paired_real_sim.py's
test on the held-out cases: pan on real images should approach the teacher's pan on sim images.

    python finetune_consistency.py outputs/deploy/ft_real_v5_recentre_s1_400k --pairs outputs/paired/pairs_v5.npz \
        --cases outputs/paired/v5_cases.npz --out outputs/deploy/ft_real_v7_consistency
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import deploy


def jitter(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = img.astype(np.float32)
    mean = x.mean()
    x = (x - mean) * rng.uniform(0.9, 1.1) + mean * rng.uniform(0.9, 1.1)
    x = x * rng.uniform(0.95, 1.05, 3) + rng.normal(0, 2.0, x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


class Net:
    """Runs a bundle's policy from cached backbone maps (the backbones are frozen)."""

    def __init__(self, policy, device):
        self.p = policy.model.policy.to(device)
        self.fe = self.p.features_extractor
        self.device = device
        if not getattr(self.p, "share_features_extractor", True):
            raise SystemExit("expects a shared features extractor")

    @torch.no_grad()
    def maps(self, imgs: np.ndarray, key: str, batch: int = 256) -> torch.Tensor:
        fe, out = self.fe, []
        for i in range(0, len(imgs), batch):
            x = torch.as_tensor(imgs[i:i + batch], device=self.device).permute(0, 3, 1, 2).float() / 255.0
            out.append(fe.backbones[key]((x - fe.mean) / fe.std).float())
        return torch.cat(out)

    def features(self, maps: dict, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fe, parts = self.fe, []
        for key in fe.cameras:
            z = fe.heads[key]["reduce"](maps[key])
            n, k = z.shape[:2]
            if fe.head == "keypoints":
                logits = z.reshape(n, k, -1)
                attn = torch.softmax(logits / fe.log_temp.exp(), dim=-1)
                gx, gy = getattr(fe, f"grid_x_{key}"), getattr(fe, f"grid_y_{key}")
                z = torch.cat([attn @ gx[:, None], attn @ gy[:, None], logits.amax(-1, keepdim=True)], dim=-1)
            z = fe.heads[key]["project"](z.reshape(n, -1))
            if fe.balanced:
                z = fe.heads[key]["norm"](z)
            parts.append(z)
        img = torch.cat(parts, 1)
        st = fe.state_net(state) if fe.balanced else state
        return torch.cat([img, st], 1), img

    def action(self, feats: torch.Tensor) -> torch.Tensor:
        return self.p.action_net(self.p.mlp_extractor.forward_actor(feats))


def sim_rollout_frames(bundle: Path, ranges_file: Path, factors: list[str], episodes: int, steps: int, seed: int):
    from envs import So101PickPlaceEnv

    policy = deploy.load_policy(bundle, device="cpu")
    rng = json.loads(ranges_file.read_text())["ranges"]
    env = So101PickPlaceEnv(**policy.env_kwargs(randomize={"factors": factors, "ranges": rng}))
    st, fr, wr = [], [], []
    for e in range(episodes):
        obs, _ = env.reset(seed=seed + e)
        for _ in range(steps):
            st.append(obs["state"]), fr.append(obs["front"][..., :3]), wr.append(obs["wrist"][..., :3])
            a, _ = policy.model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
    env.close()
    return np.asarray(st, np.float32), np.asarray(fr), np.asarray(wr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout-every", type=int, default=4)
    parser.add_argument("--jitter-copies", type=int, default=4)
    parser.add_argument("--sim-episodes", type=int, default=8)
    parser.add_argument("--sim-steps", type=int, default=300)
    parser.add_argument("--ranges", type=Path, default=Path("randomization_ranges_v4_softlight.json"))
    parser.add_argument("--factors", nargs="*", default=["appearance", "camera", "friction", "actuator", "calibration", "soft_light"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--feature-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher, student = Net(deploy.load_policy(args.bundle, device=device), device), \
        Net(deploy.load_policy(args.bundle, device=device), device)
    for p in teacher.p.parameters():
        p.requires_grad_(False)
    for p in student.p.parameters():
        p.requires_grad_(False)
    train_params = list(student.fe.heads.parameters()) + ([student.fe.log_temp] if hasattr(student.fe, "log_temp") else [])
    for p in train_params:
        p.requires_grad_(True)

    P, C = np.load(args.pairs), np.load(args.cases)
    held = set(range(0, len(C["run"]), args.holdout_every))
    tr = np.array([c not in held for c in P["case"]])
    print(f"pairs: {tr.sum()} train / {(~tr).sum()} held out ({sorted(held)} of {len(C['run'])} cases)", flush=True)

    # real (jittered copies) -> teacher on the paired sim frame
    idx = np.repeat(np.flatnonzero(tr), args.jitter_copies + 1)
    original = np.arange(len(idx)) % (args.jitter_copies + 1) == 0  # one untouched copy per pair, the rest jittered
    real_f = np.stack([P["real_front"][i] if o else jitter(P["real_front"][i], rng) for o, i in zip(original, idx)])
    real_w = np.stack([P["real_wrist"][i] if o else jitter(P["real_wrist"][i], rng) for o, i in zip(original, idx)])
    st_real = torch.as_tensor(P["state"][idx], device=device)
    print("caching backbone maps ...", flush=True)
    M_real = {"front": student.maps(real_f, "front"), "wrist": student.maps(real_w, "wrist")}
    M_pair_sim = {"front": student.maps(P["sim_front"], "front"), "wrist": student.maps(P["sim_wrist"], "wrist")}
    st_pair = torch.as_tensor(P["state"], device=device)
    s_st, s_fr, s_wr = sim_rollout_frames(args.bundle, args.ranges, args.factors, args.sim_episodes, args.sim_steps, 9000)
    print(f"sim anchor: {len(P['case'])} pair sim frames + {len(s_st)} randomized rollout frames", flush=True)
    M_sim = {"front": torch.cat([M_pair_sim["front"], student.maps(s_fr, "front")]),
             "wrist": torch.cat([M_pair_sim["wrist"], student.maps(s_wr, "wrist")])}
    st_sim = torch.cat([st_pair, torch.as_tensor(s_st, device=device)])
    with torch.no_grad():
        tf_pair, ti_pair = teacher.features(M_pair_sim, st_pair)
        ta_pair = teacher.action(tf_pair)
        tgt_real_a = ta_pair[torch.as_tensor(idx, device=device)]
        tgt_real_i = ti_pair[torch.as_tensor(idx, device=device)]
        tf_sim, ti_sim = teacher.features(M_sim, st_sim)
        tgt_sim_a = teacher.action(tf_sim)
        feat_scale = ti_sim.var(0).mean().clamp_min(1e-6)

    def held_metric(net: Net) -> dict:
        """paired test on held-out case frames: pan on real vs teacher pan on sim."""
        sel = [i for i in range(len(P["case"])) if P["case"][i] in held and P["frame"][i] == C["step"][P["case"][i]]]
        sel_all = np.flatnonzero(~tr)
        with torch.no_grad():
            def run(ids, real: bool):
                f = P["real_front"][ids] if real else P["sim_front"][ids]
                w = P["real_wrist"][ids] if real else P["sim_wrist"][ids]
                maps = {"front": net.maps(f, "front"), "wrist": net.maps(w, "wrist")}
                return net.action(net.features(maps, torch.as_tensor(P["state"][ids], device=device))[0]).cpu().numpy()
            out = {"case_frames": len(sel)}
            if sel:
                out.update(real_pan=float(run(sel, True)[:, 0].mean()), sim_pan_teacher=float(teacher_run(sel)[:, 0].mean()))
            a_r, a_t = run(sel_all, True), teacher_run(sel_all)
            out["heldout_pairs_action_mse"] = float(((a_r - a_t) ** 2).mean())
            out["heldout_pairs_pan_mean_real_vs_teacher"] = [float(a_r[:, 0].mean()), float(a_t[:, 0].mean())]
        return out

    def teacher_run(ids):
        with torch.no_grad():
            maps = {"front": teacher.maps(P["sim_front"][ids], "front"), "wrist": teacher.maps(P["sim_wrist"][ids], "wrist")}
            return teacher.action(teacher.features(maps, torch.as_tensor(P["state"][ids], device=device))[0]).cpu().numpy()

    print("before:", held_metric(student), flush=True)
    opt = torch.optim.Adam(train_params, lr=args.lr)
    n_real, n_sim = len(idx), len(st_sim)
    for ep in range(args.epochs):
        perm_r, perm_s = torch.randperm(n_real, device=device), torch.randperm(n_sim, device=device)
        steps = max(n_real, n_sim) // (args.batch // 2)
        tot = {"real": 0.0, "sim": 0.0}
        for s in range(steps):
            br = perm_r[(s * args.batch // 2 + torch.arange(args.batch // 2, device=device)) % n_real]
            bs = perm_s[(s * args.batch // 2 + torch.arange(args.batch // 2, device=device)) % n_sim]
            fr, ir = student.features({k: v[br] for k, v in M_real.items()}, st_real[br])
            fs, is_ = student.features({k: v[bs] for k, v in M_sim.items()}, st_sim[bs])
            l_real = F.mse_loss(student.action(fr), tgt_real_a[br]) + args.feature_weight * F.mse_loss(ir, tgt_real_i[br]) / feat_scale
            l_sim = F.mse_loss(student.action(fs), tgt_sim_a[bs]) + args.feature_weight * F.mse_loss(is_, ti_sim[bs]) / feat_scale
            loss = l_real + l_sim
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot["real"] += float(l_real) / steps
            tot["sim"] += float(l_sim) / steps
        if ep % 5 == 4 or ep == args.epochs - 1:
            print(f"epoch {ep + 1}: loss real {tot['real']:.4f} sim {tot['sim']:.4f} | held out {held_metric(student)}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    policy = deploy.load_policy(args.bundle, device=device)
    policy.model.policy.load_state_dict(student.p.state_dict())
    policy.model.save(args.out / "model.zip")
    src = args.bundle if args.bundle.is_dir() else args.bundle.parent
    for f in ("bc_config.json", "ppo_config.json"):
        if (src / f).is_file():
            shutil.copy(src / f, args.out / f)
    (args.out / "consistency_config.json").write_text(json.dumps(
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()} | {"held_out_cases": sorted(held)}, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
