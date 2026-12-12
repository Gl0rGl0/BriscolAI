"""train_v2.py - MAPPO training with V2 Feature Engineering (394-dim Actor, 554-dim Bounded Critic).

Features:
- 367 base egocentric observation
- 9 immediate trick context features (trick points ratio, temporary trick winner relative seat, leading suit)
- 18 semantic card metadata (is_trump, normalized points, normalized strength rank for hand and table)
- Bounded Tanh Critic V(s) in [-1.5, +1.5]
- Cross-compatible evaluation: can benchmark directly against V1 models (367-dim) or V2 models (394-dim)
"""

import os
import sys
import time
import argparse
import random
import csv
import re
import glob
from typing import List, Tuple, Dict, Optional

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from environment import ACTOR_OBS_DIM, CRITIC_STATE_DIM, ACTION_DIM, ACTOR_OBS_DIM_V2, CRITIC_STATE_DIM_V2
from environment_gpu import BriscolaVectorEnvGPU_V2
from models import Actor, Critic, ActorV2, CriticV2
from plot_training import generate_plots


class CheckpointPoolV2:
    """Historical checkpoint pool for league training with V2 models."""

    def __init__(self, checkpoint_dir: str = "checkpoints_v2", device: torch.device = torch.device("cpu"), max_size: int = 20):
        self.checkpoint_dir = checkpoint_dir
        self.device = device
        self.max_size = max_size
        self.checkpoints: List[str] = []
        os.makedirs(checkpoint_dir, exist_ok=True)
        self._discover_existing()

    def _discover_existing(self) -> None:
        files = sorted(glob.glob(os.path.join(self.checkpoint_dir, "actor_v2_iter_*.pt")))
        self.checkpoints = files[-self.max_size:]

    def save(self, actor: ActorV2, iteration: int) -> None:
        path = os.path.join(self.checkpoint_dir, f"actor_v2_iter_{iteration:05d}.pt")
        torch.save(actor.state_dict(), path)
        if path not in self.checkpoints:
            self.checkpoints.append(path)
        if len(self.checkpoints) > self.max_size:
            oldest = self.checkpoints.pop(0)
            if os.path.exists(oldest):
                try:
                    os.remove(oldest)
                except Exception:
                    pass

    def sample_model(self) -> Optional[ActorV2]:
        if not self.checkpoints:
            return None
        path = random.choice(self.checkpoints)
        try:
            state_dict = torch.load(path, map_location=self.device, weights_only=True)
            in_dim = state_dict["net.0.weight"].shape[1]
            if in_dim != ACTOR_OBS_DIM_V2:
                return None
            opponent = ActorV2().to(self.device)
            opponent.load_state_dict(state_dict)
            opponent.eval()
            return opponent
        except Exception:
            return None


def warm_start_actor_v2_from_v1(actor_v2: ActorV2, v1_checkpoint_path: str, device: torch.device) -> None:
    """Net2Net weight transplant: copies knowledge from a 367-dim Actor into a 394-dim ActorV2.
    
    The first 367 input features are identical, so their weight columns are copied 1:1.
    The new 27 feature columns are initialized to 0, ensuring identity behavior at step 0.
    All downstream layers (LayerNorms and hidden Linears) are copied exactly.
    """
    state_v1 = torch.load(v1_checkpoint_path, map_location=device, weights_only=True)
    with torch.no_grad():
        actor_v2.net[0].weight[:, :ACTOR_OBS_DIM].copy_(state_v1["net.0.weight"])
        actor_v2.net[0].weight[:, ACTOR_OBS_DIM:].zero_()
        actor_v2.net[0].bias.copy_(state_v1["net.0.bias"])
        actor_v2.net[1].weight.copy_(state_v1["net.1.weight"])
        actor_v2.net[1].bias.copy_(state_v1["net.1.bias"])
        actor_v2.net[3].weight.copy_(state_v1["net.3.weight"])
        actor_v2.net[3].bias.copy_(state_v1["net.3.bias"])
        actor_v2.net[4].weight.copy_(state_v1["net.4.weight"])
        actor_v2.net[4].bias.copy_(state_v1["net.4.bias"])
        actor_v2.net[6].weight.copy_(state_v1["net.6.weight"])
        actor_v2.net[6].bias.copy_(state_v1["net.6.bias"])
    print(f"[★] Net2Net Warm Start COMPLETE: Transferred 100% weights from {v1_checkpoint_path} into ActorV2!")


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(rewards.shape[2], device=rewards.device)
    
    for p in range(4):
        p_rewards = rewards[:, p, :]
        p_values = values[:, p, :]
        p_dones = dones[:, p, :]
        last_gae.zero_()
        for t in reversed(range(10)):
            if t == 9:
                next_val = torch.zeros_like(last_gae)
                non_terminal = torch.zeros_like(last_gae)
            else:
                next_val = p_values[t + 1]
                non_terminal = 1.0 - p_dones[t + 1].float()
            delta = p_rewards[t] + gamma * next_val * non_terminal - p_values[t]
            last_gae = delta + gamma * lam * non_terminal * last_gae
            advantages[t, p, :] = last_gae

    returns = advantages + values
    return advantages, returns


def collect_rollouts_v2(
    env: BriscolaVectorEnvGPU_V2,
    actor: ActorV2,
    critic: CriticV2,
    device: torch.device,
    checkpoint_pool: CheckpointPoolV2,
    league_prob: float = 0.2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    B = env.num_envs
    env.reset()

    num_league_envs = int(B * league_prob)
    has_league = (num_league_envs > 0) and (len(checkpoint_pool.checkpoints) > 0)
    league_actor = checkpoint_pool.sample_model() if has_league else None
    league_env_mask = np.zeros(B, dtype=bool)
    if has_league and league_actor is not None:
        league_env_mask[B - num_league_envs:] = True
    league_env_mask_t = torch.from_numpy(league_env_mask).to(device)

    buf_obs = torch.zeros((10, 4, B, ACTOR_OBS_DIM_V2), dtype=torch.float32, device=device)
    buf_state = torch.zeros((10, 4, B, CRITIC_STATE_DIM_V2), dtype=torch.float32, device=device)
    buf_mask = torch.zeros((10, 4, B, ACTION_DIM), dtype=torch.bool, device=device)
    buf_actions = torch.zeros((10, 4, B), dtype=torch.long, device=device)
    buf_logprobs = torch.zeros((10, 4, B), dtype=torch.float32, device=device)
    buf_values = torch.zeros((10, 4, B), dtype=torch.float32, device=device)
    buf_rewards = torch.zeros((10, 4, B), dtype=torch.float32, device=device)
    buf_dones = torch.zeros((10, 4, B), dtype=torch.bool, device=device)

    batch_idx = env.batch_idx

    with torch.no_grad():
        for step in range(40):
            trick_idx = step // 4
            curr_p = env.get_current_player().long()
            obs_t, state_t, mask_t = env.get_observations()

            actions_t, log_probs_t = actor.get_action(obs_t, mask_t)
            values_t = critic(state_t)

            if has_league and league_actor is not None:
                is_team1 = (curr_p % 2 == 1)
                override_mask = league_env_mask_t & is_team1
                if override_mask.any():
                    override_idx = torch.where(override_mask)[0]
                    l_act, l_logp = league_actor.get_action(obs_t[override_idx], mask_t[override_idx])
                    actions_t[override_idx] = l_act
                    log_probs_t[override_idx] = l_logp

            buf_obs[trick_idx, curr_p, batch_idx] = obs_t
            buf_state[trick_idx, curr_p, batch_idx] = state_t
            buf_mask[trick_idx, curr_p, batch_idx] = mask_t
            buf_actions[trick_idx, curr_p, batch_idx] = actions_t
            buf_logprobs[trick_idx, curr_p, batch_idx] = log_probs_t
            buf_values[trick_idx, curr_p, batch_idx] = values_t

            env.engine.play_card(actions_t)

    t0_scores_t = env.engine.scores[:, 0].float()
    t1_scores_t = env.engine.scores[:, 1].float()
    t0_scores = t0_scores_t.cpu().numpy()
    t1_scores = t1_scores_t.cpu().numpy()

    r0 = (t0_scores_t - 60.0) / 60.0
    r1 = (t1_scores_t - 60.0) / 60.0
    t0_win = (t0_scores_t > 60.0)
    t1_win = (t1_scores_t > 60.0)
    bonus0 = torch.where(t0_win, 0.5, torch.where(t1_win, -0.5, 0.0))
    bonus1 = torch.where(t1_win, 0.5, torch.where(t0_win, -0.5, 0.0))

    for p in range(4):
        buf_dones[9, p, :] = True
        if p % 2 == 0:
            buf_rewards[9, p, :] = r0 + bonus0
        else:
            buf_rewards[9, p, :] = r1 + bonus1

    advantages, returns = compute_gae(buf_rewards, buf_values, buf_dones)

    N = 10 * 4 * B
    all_obs = buf_obs.view(N, ACTOR_OBS_DIM_V2)
    all_state = buf_state.view(N, CRITIC_STATE_DIM_V2)
    all_mask = buf_mask.view(N, ACTION_DIM)
    all_actions = buf_actions.view(N)
    all_logprobs = buf_logprobs.view(N)
    all_advantages = advantages.view(N)
    all_returns = returns.view(N)

    if has_league and league_actor is not None:
        buf_train_mask = torch.ones((10, 4, B), dtype=torch.bool, device=device)
        buf_train_mask[:, 1, league_env_mask_t] = False
        buf_train_mask[:, 3, league_env_mask_t] = False
        valid_idx = buf_train_mask.view(-1)
        all_obs = all_obs[valid_idx]
        all_state = all_state[valid_idx]
        all_mask = all_mask[valid_idx]
        all_actions = all_actions[valid_idx]
        all_logprobs = all_logprobs[valid_idx]
        all_advantages = all_advantages[valid_idx]
        all_returns = all_returns[valid_idx]

    t0_wins = np.sum(t0_scores > 60)
    t0_draws = np.sum(t0_scores == 60)
    metrics = {
        "win_rate": float(t0_wins) / float(B),
        "draw_rate": float(t0_draws) / float(B),
        "mean_reward": float(buf_rewards[:, 0, :].mean().item()),
        "mean_t0_score": float(np.mean(t0_scores)),
        "mean_t1_score": float(np.mean(t1_scores)),
    }

    return all_obs, all_state, all_mask, all_actions, all_logprobs, all_returns, all_advantages, metrics


def ppo_update_v2(
    actor: ActorV2,
    critic: CriticV2,
    optimizer_actor: optim.Optimizer,
    optimizer_critic: optim.Optimizer,
    obs: torch.Tensor,
    state: torch.Tensor,
    action_mask: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    returns: torch.Tensor,
    advantages: torch.Tensor,
    scaler: Optional[torch.amp.GradScaler] = None,
    clip_eps: float = 0.2,
    ent_coef: float = 0.001,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    num_epochs: int = 4,
    batch_size: int = 4096,
) -> Dict[str, float]:
    dataset_size = obs.shape[0]
    adv_mean = advantages.mean()
    adv_std = advantages.std() + 1e-8
    norm_adv = (advantages - adv_mean) / adv_std

    total_policy_loss = 0.0
    total_value_loss = 0.0
    total_entropy = 0.0
    updates_count = 0

    indices = np.arange(dataset_size)
    use_cuda = (obs.device.type == "cuda")

    for _ in range(num_epochs):
        np.random.shuffle(indices)
        for start_idx in range(0, dataset_size, batch_size):
            batch_indices = indices[start_idx : start_idx + batch_size]
            b_obs = obs[batch_indices]
            b_state = state[batch_indices]
            b_mask = action_mask[batch_indices]
            b_actions = actions[batch_indices]
            b_old_logp = old_log_probs[batch_indices]
            b_returns = returns[batch_indices]
            b_adv = norm_adv[batch_indices]

            if scaler is not None and use_cuda:
                with torch.amp.autocast('cuda'):
                    log_probs, entropy = actor.evaluate_action(b_obs, b_mask, b_actions)
                    ratios = torch.exp(log_probs - b_old_logp)
                    surr1 = ratios * b_adv
                    surr2 = torch.clamp(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv
                    policy_loss = -torch.min(surr1, surr2).mean() - ent_coef * entropy.mean()
                    values = critic(b_state)
                    value_loss = nn.functional.mse_loss(values, b_returns)

                optimizer_actor.zero_grad()
                scaler.scale(policy_loss).backward()
                scaler.unscale_(optimizer_actor)
                nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
                scaler.step(optimizer_actor)

                optimizer_critic.zero_grad()
                scaler.scale(vf_coef * value_loss).backward()
                scaler.unscale_(optimizer_critic)
                nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                scaler.step(optimizer_critic)
                scaler.update()
            else:
                log_probs, entropy = actor.evaluate_action(b_obs, b_mask, b_actions)
                ratios = torch.exp(log_probs - b_old_logp)
                surr1 = ratios * b_adv
                surr2 = torch.clamp(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv
                policy_loss = -torch.min(surr1, surr2).mean() - ent_coef * entropy.mean()
                values = critic(b_state)
                value_loss = nn.functional.mse_loss(values, b_returns)

                optimizer_actor.zero_grad()
                policy_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
                optimizer_actor.step()

                optimizer_critic.zero_grad()
                (vf_coef * value_loss).backward()
                nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                optimizer_critic.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_entropy += entropy.mean().item()
            updates_count += 1

    return {
        "policy_loss": total_policy_loss / updates_count,
        "value_loss": total_value_loss / updates_count,
        "entropy": total_entropy / updates_count,
    }


def evaluate_v2_against_baseline(
    eval_env: BriscolaVectorEnvGPU_V2,
    actor_v2: ActorV2,
    baseline_actor: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate ActorV2 against any baseline (supports both V1 367-dim and V2 394-dim baselines)."""
    B = eval_env.num_envs
    eval_env.reset()
    baseline_in_features = baseline_actor.net[0].in_features

    with torch.no_grad():
        for _ in range(40):
            curr_p = eval_env.get_current_player().long()
            obs_v2, _, mask = eval_env.get_observations()

            act_current, _ = actor_v2.get_action(obs_v2, mask, deterministic=True)

            # If baseline is V1 (367-dim), slice the first 367 features; if V2, pass full 394
            if baseline_in_features == ACTOR_OBS_DIM:
                obs_baseline = obs_v2[:, :ACTOR_OBS_DIM]
            else:
                obs_baseline = obs_v2
            act_baseline, _ = baseline_actor.get_action(obs_baseline, mask, deterministic=True)

            # Team 0 (0 & 2): ActorV2 | Team 1 (1 & 3): Baseline
            is_team0 = (curr_p % 2 == 0)
            actions = torch.where(is_team0, act_current, act_baseline)
            eval_env.engine.play_card(actions)

    t0_scores = eval_env.engine.scores[:, 0].float()
    win_rate = float((t0_scores > 60).sum().item()) / float(B)
    mean_score = float(t0_scores.mean().item())
    return win_rate, mean_score


def train_v2(
    num_envs: int = 1024,
    total_iterations: int = 500,
    lr: float = 3e-4,
    batch_size: int = 4096,
    eval_interval: int = 25,
    checkpoint_interval: int = 50,
    save_dir: str = "checkpoints_v2",
    seed: int = 42,
    baseline_path: str = "checkpoints/baseline_campione_gen1.pt",
    warm_start_path: Optional[str] = None,
    resume_path: Optional[str] = None,
    auto_promote: bool = True,
    promote_threshold: float = 0.53,
    ent_coef: float = 0.0001,
) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Initializing MAPPO V2 Training on device: {device} ({torch.cuda.get_device_name(0)})")
    print(f"    Features: 443-dim Actor (Context + Semantics + Endgame Partner Reveal) | 603-dim Bounded Critic")
    print(f"    Parallel Envs: {num_envs} | Batch Size: {batch_size} | Eval Interval: {eval_interval} | Ent Coef: {ent_coef}")

    os.makedirs(save_dir, exist_ok=True)
    best_actor_path = os.path.join(save_dir, "best_actor_v2.pt")

    env = BriscolaVectorEnvGPU_V2(num_envs=num_envs, device=device)
    eval_env = BriscolaVectorEnvGPU_V2(num_envs=256, device=device)

    actor = ActorV2().to(device)
    critic = CriticV2().to(device)
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None

    start_iteration = 1
    total_steps = 0
    prev_elapsed = 0.0
    csv_path = "metrics_v2.csv"
    curves_path = "training_curves_v2.png"

    if resume_path:
        if resume_path == "latest":
            candidates = sorted(
                glob.glob(os.path.join(save_dir, "actor_v2_iter_*.pt")),
                key=lambda p: [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', p)]
            )
            best_p = os.path.join(save_dir, "best_actor_v2.pt")
            if os.path.exists(best_p):
                target_ckpt = best_p
            elif candidates:
                target_ckpt = candidates[-1]
            else:
                target_ckpt = None
        else:
            target_ckpt = resume_path

        if target_ckpt and os.path.exists(target_ckpt):
            state_dict = torch.load(target_ckpt, map_location=device, weights_only=True)
            actor.load_state_dict(state_dict)
            print(f"[+] Successfully RESUMED ActorV2 weights from: {target_ckpt}")

            # Check CSV to resume iteration and steps
            if os.path.exists(csv_path):
                try:
                    with open(csv_path, mode="r", encoding="utf-8") as f:
                        lines = [line.strip() for line in f.readlines() if line.strip()]
                    if len(lines) > 1:
                        last_row = lines[-1].split(",")
                        start_iteration = int(last_row[0]) + 1
                        total_steps = int(last_row[1])
                        if len(last_row) > 2:
                            prev_elapsed = float(last_row[2])
                        print(f"[+] Resuming from Iteration {start_iteration} (Total Steps: {total_steps:,})")
                except Exception as e:
                    print(f"[!] Warning reading {csv_path}: {e}")
        else:
            print(f"[!] Warning: Specified resume checkpoint '{target_ckpt}' not found. Starting fresh.")
    elif warm_start_path and os.path.exists(warm_start_path):
        warm_start_actor_v2_from_v1(actor, warm_start_path, device)

    # Load baseline
    current_gen = 1
    if baseline_path and "gen" in baseline_path:
        m = re.search(r"gen(\d+)", baseline_path)
        if m:
            current_gen = int(m.group(1))

    baseline_actor: Optional[nn.Module] = None
    if os.path.exists(baseline_path):
        state_dict = torch.load(baseline_path, map_location=device, weights_only=True)
        first_weight = state_dict.get("net.0.weight")
        in_dim = first_weight.shape[1] if first_weight is not None else ACTOR_OBS_DIM
        baseline_actor = ActorV2().to(device) if in_dim == ACTOR_OBS_DIM_V2 else Actor().to(device)
        baseline_actor.load_state_dict(state_dict)
        baseline_actor.eval()
        print(f"[+] Loaded baseline anchor (Gen {current_gen}, in_features={in_dim}) from: {baseline_path}")

    if not (resume_path and os.path.exists(csv_path)):
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "iteration", "total_steps", "time_sec", "fps",
                "win_rate", "draw_rate", "mean_score",
                "vs_base_win", "vs_base_score",
                "policy_loss", "value_loss", "entropy"
            ])

    optimizer_actor = optim.Adam(actor.parameters(), lr=lr, eps=1e-5)
    optimizer_critic = optim.Adam(critic.parameters(), lr=lr, eps=1e-5)
    checkpoint_pool = CheckpointPoolV2(checkpoint_dir=save_dir, device=device)

    best_win_rate = 0.0
    vs_base_win = 0.5
    vs_base_score = 60.0
    start_time = time.perf_counter()

    print("\n" + "=" * 105)
    print(f"{'Iter':>6} | {'FPS':>7} | {'SelfPlay':>8} | {'VsBaseWin':>9} | {'VsBasePts':>9} | {'MeanPts':>8} | {'ValLoss':>8} | {'Entropy':>7} | {'Time':>7}")
    print("=" * 105)

    end_iteration = start_iteration + total_iterations - 1 if total_iterations < start_iteration else total_iterations
    for iteration in range(start_iteration, end_iteration + 1):
        iter_start = time.perf_counter()

        (
            obs, state, action_mask, actions,
            old_log_probs, returns, advantages,
            metrics
        ) = collect_rollouts_v2(
            env=env,
            actor=actor,
            critic=critic,
            device=device,
            checkpoint_pool=checkpoint_pool,
            league_prob=0.2,
        )

        batch_size_n = obs.shape[0]
        total_steps += batch_size_n

        loss_info = ppo_update_v2(
            actor=actor,
            critic=critic,
            optimizer_actor=optimizer_actor,
            optimizer_critic=optimizer_critic,
            obs=obs,
            state=state,
            action_mask=action_mask,
            actions=actions,
            old_log_probs=old_log_probs,
            returns=returns,
            advantages=advantages,
            scaler=scaler,
            ent_coef=ent_coef,
            batch_size=batch_size,
        )

        if baseline_actor is not None:
            if iteration == 1 or iteration % eval_interval == 0 or iteration == total_iterations:
                vs_base_win, vs_base_score = evaluate_v2_against_baseline(eval_env, actor, baseline_actor, device)

                if auto_promote and vs_base_win >= promote_threshold and vs_base_score > 60.0:
                    current_gen += 1
                    new_baseline_path = os.path.join(save_dir, f"baseline_campione_gen{current_gen}.pt")
                    torch.save(actor.state_dict(), new_baseline_path)
                    checkpoint_pool.save(actor, iteration)
                    baseline_actor = ActorV2().to(device)
                    baseline_actor.load_state_dict(actor.state_dict())
                    baseline_actor.eval()
                    print("\n" + "★" * 80)
                    print(f" [👑 AUTO-PROMOTE V2] Promoted to Generation {current_gen}!")
                    print(f"     Outperformed previous baseline with {vs_base_win:.2%} Win Rate ({vs_base_score:.1f} pts)!")
                    print(f"     Saved to: {new_baseline_path}")
                    print("★" * 80 + "\n")
                    vs_base_win = 0.50
                    vs_base_score = 60.0
        else:
            vs_base_win = metrics["win_rate"]
            vs_base_score = metrics["mean_t0_score"]

        iter_time = time.perf_counter() - iter_start
        fps = int(batch_size_n / iter_time)
        elapsed = prev_elapsed + (time.perf_counter() - start_time)

        with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                iteration, total_steps, f"{elapsed:.2f}", fps,
                f"{metrics['win_rate']:.4f}", f"{metrics['draw_rate']:.4f}",
                f"{metrics['mean_t0_score']:.2f}", f"{vs_base_win:.4f}",
                f"{vs_base_score:.2f}", f"{loss_info['policy_loss']:.6f}",
                f"{loss_info['value_loss']:.6f}", f"{loss_info['entropy']:.4f}",
            ])

        if iteration % checkpoint_interval == 0:
            checkpoint_pool.save(actor, iteration)
            generate_plots(csv_path=csv_path, output_path=curves_path, show_gui=False)

        bench_score = vs_base_win if baseline_actor is not None else metrics["win_rate"]
        if bench_score >= best_win_rate and iteration >= 5:
            best_win_rate = bench_score
            torch.save(actor.state_dict(), best_actor_path)

        print(
            f"{iteration:6d} | "
            f"{fps:7d} | "
            f"{metrics['win_rate']:7.2%} | "
            f"{vs_base_win:8.2%} | "
            f"{vs_base_score:9.1f} | "
            f"{metrics['mean_t0_score']:8.1f} | "
            f"{loss_info['value_loss']:8.4f} | "
            f"{loss_info['entropy']:7.3f} | "
            f"{elapsed:6.1f}s"
        )
        sys.stdout.flush()

    torch.save(actor.state_dict(), best_actor_path)
    generate_plots(csv_path=csv_path, output_path=curves_path, show_gui=False)
    print("\n" + "=" * 105)
    print(f" V2 Training complete! Total steps: {total_steps:,} in {time.perf_counter() - start_time:.1f}s")
    print(f" Best Actor V2 model saved to: {os.path.abspath(best_actor_path)}")
    print("=" * 105)


if __name__ == "__main__":
    gen_checkpoints = sorted(
        glob.glob("checkpoints/baseline_campione_gen*.pt") + glob.glob("checkpoints_v2/baseline_campione_gen*.pt"),
        key=lambda p: [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', p)]
    )
    if gen_checkpoints:
        default_baseline = gen_checkpoints[-1]
    elif os.path.exists("checkpoints/best_actor.pt"):
        default_baseline = "checkpoints/best_actor.pt"
    else:
        default_baseline = "checkpoints/baseline_campione_gen1.pt"

    default_warm_start = "checkpoints/baseline_campione_gen8.pt" if os.path.exists("checkpoints/baseline_campione_gen8.pt") else default_baseline

    parser = argparse.ArgumentParser(description="Train 4-Player Briscola AI with MAPPO V2 (Feature Engineered)")
    parser.add_argument("--num_envs", type=int, default=1024, help="Number of parallel environments (default: 1024)")
    parser.add_argument("--iterations", type=int, default=500, help="Total training iterations (default: 500)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate (default: 3e-4)")
    parser.add_argument("--batch_size", type=int, default=4096, help="PPO minibatch size (default: 4096)")
    parser.add_argument("--eval_interval", type=int, default=25, help="Benchmark vs baseline interval (default: 25)")
    parser.add_argument("--checkpoint_interval", type=int, default=50, help="Checkpoint interval (default: 50)")
    parser.add_argument("--save_dir", type=str, default="checkpoints_v2", help="Directory to save V2 checkpoints (default: checkpoints_v2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--baseline_model", type=str, default=default_baseline, help=f"Path to baseline model (default: {default_baseline})")
    parser.add_argument("--warm_start", type=str, default=default_warm_start, help=f"Path to V1 champion checkpoint to warm-start weights from (default: {default_warm_start})")
    parser.add_argument("--no_warm_start", action="store_true", help="Start training V2 from scratch instead of warm-starting from V1 champion")
    parser.add_argument("--resume", nargs="?", const="latest", default=None, help="Resume training from an existing V2 checkpoint (default: latest in save_dir)")
    parser.add_argument("--auto_promote", action="store_true", default=True, help="Automatically promote model to new champion generation (default: True)")
    parser.add_argument("--no_auto_promote", action="store_true", help="Disable auto-promotion")
    parser.add_argument("--promote_threshold", type=float, default=0.53, help="Win rate threshold for auto-promotion (default: 0.53)")
    parser.add_argument("--ent_coef", type=float, default=0.0001, help="Entropy coefficient (default: 0.0001)")
    args = parser.parse_args()

    warm_start_file = None if args.no_warm_start else args.warm_start
    auto_promote_flag = False if args.no_auto_promote else args.auto_promote

    train_v2(
        num_envs=args.num_envs,
        total_iterations=args.iterations,
        lr=args.lr,
        batch_size=args.batch_size,
        eval_interval=args.eval_interval,
        checkpoint_interval=args.checkpoint_interval,
        save_dir=args.save_dir,
        seed=args.seed,
        baseline_path=args.baseline_model,
        warm_start_path=warm_start_file,
        resume_path=args.resume,
        auto_promote=auto_promote_flag,
        promote_threshold=args.promote_threshold,
        ent_coef=args.ent_coef,
    )
