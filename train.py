"""train.py - MAPPO training with Self-Play and League Checkpoint Pool for 4-Player Briscola.

Optimized for AMD Ryzen 7 3700X + NVIDIA RTX 2060 Super (CUDA).
Implements:
- Centralized Training with Decentralized Execution (CTDE)
- Egocentric coordinate canonicalization
- GAE (lambda=0.95, gamma=0.99)
- PPO Clipped Objective (eps=0.2), entropy bonus, value loss
- League / Historical checkpoint pool (80% self-play, 20% past checkpoints)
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

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from engine import BriscolaEngine
from environment import BriscolaVectorEnv, ACTOR_OBS_DIM, CRITIC_STATE_DIM, ACTION_DIM
from environment_gpu import BriscolaVectorEnvGPU
from models import Actor, Critic
from plot_training import generate_plots


class RolloutBuffer:
    """Buffer storing multi-agent transitions for MAPPO updates."""

    def __init__(self, capacity: int, device: torch.device):
        self.capacity = capacity
        self.device = device

        self.obs = torch.zeros((capacity, ACTOR_OBS_DIM), dtype=torch.float32, device=device)
        self.state = torch.zeros((capacity, CRITIC_STATE_DIM), dtype=torch.float32, device=device)
        self.action_mask = torch.zeros((capacity, ACTION_DIM), dtype=torch.bool, device=device)
        self.actions = torch.zeros(capacity, dtype=torch.long, device=device)
        self.log_probs = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.values = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.rewards = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.dones = torch.zeros(capacity, dtype=torch.bool, device=device)
        self.returns = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.advantages = torch.zeros(capacity, dtype=torch.float32, device=device)

        self.ptr = 0

    def add(
        self,
        obs: torch.Tensor,
        state: torch.Tensor,
        action_mask: torch.Tensor,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
    ) -> None:
        """Add batch of transitions to buffer."""
        n = obs.shape[0]
        idx = slice(self.ptr, self.ptr + n)
        self.obs[idx] = obs
        self.state[idx] = state
        self.action_mask[idx] = action_mask
        self.actions[idx] = action
        self.log_probs[idx] = log_prob
        self.values[idx] = value
        self.rewards[idx] = reward
        self.dones[idx] = done
        self.ptr += n

    def clear(self) -> None:
        self.ptr = 0


class CheckpointPool:
    """Manages historical actor checkpoints for league self-play."""

    def __init__(self, checkpoint_dir: str = "checkpoints", device: torch.device = torch.device("cpu")):
        self.checkpoint_dir = checkpoint_dir
        self.device = device
        self.checkpoints: List[str] = []
        os.makedirs(checkpoint_dir, exist_ok=True)
        self._refresh()

    def _refresh(self) -> None:
        if os.path.exists(self.checkpoint_dir):
            files = [
                os.path.join(self.checkpoint_dir, f)
                for f in os.listdir(self.checkpoint_dir)
                if f.startswith("actor_iter_") and f.endswith(".pt")
            ]
            self.checkpoints = sorted(files)

    def save(self, actor: Actor, iteration: int) -> str:
        path = os.path.join(self.checkpoint_dir, f"actor_iter_{iteration:05d}.pt")
        torch.save(actor.state_dict(), path)
        self.checkpoints.append(path)
        return path

    def sample_model(self) -> Optional[Actor]:
        """Load and return an actor sampled randomly from historical checkpoints."""
        if not self.checkpoints:
            return None
        chosen = random.choice(self.checkpoints)
        model = Actor().to(self.device)
        model.load_state_dict(torch.load(chosen, map_location=self.device, weights_only=True))
        model.eval()
        return model


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE) per player trajectory."""
    T, P, B = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros((P, B), device=rewards.device)
    
    # ponytail: reverse loop computes GAE over tricks for each player independently
    for k in reversed(range(T)):
        if k == T - 1:
            next_val = torch.zeros((P, B), device=rewards.device)
        else:
            next_val = values[k + 1]
            
        non_terminal = 1.0 - dones[k].float()
        delta = rewards[k] + gamma * next_val * non_terminal - values[k]
        last_gae = delta + gamma * lam * non_terminal * last_gae
        advantages[k] = last_gae
        
    returns = advantages + values
    return advantages, returns


def collect_rollouts(
    env,
    actor: Actor,
    critic: Critic,
    device: torch.device,
    checkpoint_pool: CheckpointPool,
    league_prob: float = 0.2,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    Dict[str, float]
]:
    """Execute 1 full game (10 tricks, 40 steps) across all environments and collect transitions.
    
    Trajectories are stored per trick and player to ensure uncorrupted GAE calculation.
    """
    is_gpu = isinstance(env, BriscolaVectorEnvGPU)
    B = env.num_envs
    env.reset()
    
    # Setup league opponents for 20% of environments
    num_league_envs = int(B * league_prob)
    has_league = (num_league_envs > 0) and (len(checkpoint_pool.checkpoints) > 0)
    league_actor = checkpoint_pool.sample_model() if has_league else None
    league_env_mask = np.zeros(B, dtype=bool)
    if has_league and league_actor is not None:
        league_env_mask[B - num_league_envs:] = True
    league_env_mask_t = torch.from_numpy(league_env_mask).to(device)

    # Trajectory storage per trick (10), player (4), and environment (B)
    buf_obs = torch.zeros((10, 4, B, ACTOR_OBS_DIM), dtype=torch.float32, device=device)
    buf_state = torch.zeros((10, 4, B, CRITIC_STATE_DIM), dtype=torch.float32, device=device)
    buf_mask = torch.zeros((10, 4, B, ACTION_DIM), dtype=torch.bool, device=device)
    buf_actions = torch.zeros((10, 4, B), dtype=torch.long, device=device)
    buf_logprobs = torch.zeros((10, 4, B), dtype=torch.float32, device=device)
    buf_values = torch.zeros((10, 4, B), dtype=torch.float32, device=device)
    buf_rewards = torch.zeros((10, 4, B), dtype=torch.float32, device=device)
    buf_dones = torch.zeros((10, 4, B), dtype=torch.bool, device=device)
    
    batch_idx = torch.arange(B, device=device)
    
    with torch.no_grad():
        for step in range(40):
            trick_idx = step // 4
            if is_gpu:
                curr_p_t = env.get_current_player().long()
                obs_t, state_t, mask_t = env.get_observations()
            else:
                curr_p = env.get_current_player()  # (B,) int8
                curr_p_t = torch.from_numpy(curr_p).to(device).long()
                obs_np, state_np, mask_np = env.get_observations()
                obs_t = torch.from_numpy(obs_np).to(device)
                state_t = torch.from_numpy(state_np).to(device)
                mask_t = torch.from_numpy(mask_np).to(device)
            
            # Predict actions from current actor
            actions_t, log_probs_t = actor.get_action(obs_t, mask_t)
            values_t = critic(state_t)
            
            # If league opponent active: override Team 1 (players 1 and 3) actions in league envs
            if has_league and league_actor is not None:
                is_team1 = (curr_p_t % 2 == 1)
                override_mask = league_env_mask_t & is_team1
                if override_mask.any():
                    override_idx = torch.where(override_mask)[0]
                    l_act, l_logp = league_actor.get_action(obs_t[override_idx], mask_t[override_idx])
                    actions_t[override_idx] = l_act
                    log_probs_t[override_idx] = l_logp
            
            # Store in (10, 4, B, ...) buffer
            buf_obs[trick_idx, curr_p_t, batch_idx] = obs_t
            buf_state[trick_idx, curr_p_t, batch_idx] = state_t
            buf_mask[trick_idx, curr_p_t, batch_idx] = mask_t
            buf_actions[trick_idx, curr_p_t, batch_idx] = actions_t
            buf_logprobs[trick_idx, curr_p_t, batch_idx] = log_probs_t
            buf_values[trick_idx, curr_p_t, batch_idx] = values_t
            
            # Step environments
            if is_gpu:
                env.engine.play_card(actions_t)
            else:
                actions_np = actions_t.cpu().numpy()
                env.engine.play_card(actions_np)
            
    # Game finished! Pure terminal team return at trick 9
    # ponytail: pure team payoff prevents teammate cannibalism and short-sighted trick eating
    if is_gpu:
        t0_scores_t = env.engine.scores[:, 0].float()
        t1_scores_t = env.engine.scores[:, 1].float()
        t0_scores = t0_scores_t.cpu().numpy()
        t1_scores = t1_scores_t.cpu().numpy()
    else:
        t0_scores = env.engine.scores[:, 0].astype(np.float32)
        t1_scores = env.engine.scores[:, 1].astype(np.float32)
        t0_scores_t = torch.from_numpy(t0_scores).to(device)
        t1_scores_t = torch.from_numpy(t1_scores).to(device)
    
    # Team score differential: (score - 60) / 60 in [-1.0, 1.0]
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

    # Compute GAE strictly across tricks for each player independently
    advantages, returns = compute_gae(buf_rewards, buf_values, buf_dones)

    # Flatten tensors: (10, 4, B, ...) -> (40 * B, ...)
    N = 10 * 4 * B
    all_obs = buf_obs.view(N, ACTOR_OBS_DIM)
    all_state = buf_state.view(N, CRITIC_STATE_DIM)
    all_mask = buf_mask.view(N, ACTION_DIM)
    all_actions = buf_actions.view(N)
    all_logprobs = buf_logprobs.view(N)
    all_advantages = advantages.view(N)
    all_returns = returns.view(N)

    # Filter out transitions played by league opponent to keep PPO data on-policy
    if has_league and league_actor is not None:
        buf_train_mask = torch.ones((10, 4, B), dtype=torch.bool, device=device)
        league_envs_t = torch.from_numpy(league_env_mask).to(device)
        buf_train_mask[:, 1, league_envs_t] = False
        buf_train_mask[:, 3, league_envs_t] = False
        valid_idx = buf_train_mask.view(-1)
        
        all_obs = all_obs[valid_idx]
        all_state = all_state[valid_idx]
        all_mask = all_mask[valid_idx]
        all_actions = all_actions[valid_idx]
        all_logprobs = all_logprobs[valid_idx]
        all_advantages = all_advantages[valid_idx]
        all_returns = all_returns[valid_idx]

    # Calculate metrics
    t0_wins = np.sum(t0_scores > 60)
    t0_draws = np.sum(t0_scores == 60)
    win_rate = float(t0_wins) / float(B)
    draw_rate = float(t0_draws) / float(B)
    mean_reward = float(buf_rewards[:, 0, :].mean().item())
    
    metrics = {
        "win_rate": win_rate,
        "draw_rate": draw_rate,
        "mean_reward": mean_reward,
        "mean_t0_score": float(np.mean(t0_scores)),
        "mean_t1_score": float(np.mean(t1_scores)),
    }
    
    return (
        all_obs, all_state, all_mask, all_actions,
        all_logprobs, all_returns, all_advantages,
        metrics
    )


def ppo_update(
    actor: Actor,
    critic: Critic,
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
    ent_coef: float = 0.01,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    num_epochs: int = 4,
    batch_size: int = 2048,
) -> Dict[str, float]:
    """Run mini-batch PPO updates on collected rollout buffer with Tensor Core batching."""
    dataset_size = obs.shape[0]
    
    # Normalize advantages
    adv_mean = advantages.mean()
    adv_std = advantages.std() + 1e-8
    norm_adv = (advantages - adv_mean) / adv_std
    
    total_policy_loss = 0.0
    total_value_loss = 0.0
    total_entropy = 0.0
    updates_count = 0

    indices = np.arange(dataset_size)
    
    for _ in range(num_epochs):
        np.random.shuffle(indices)
        for start in range(0, dataset_size, batch_size):
            end = start + batch_size
            b_idx = indices[start:end]
            
            b_obs = obs[b_idx]
            b_state = state[b_idx]
            b_mask = action_mask[b_idx]
            b_act = actions[b_idx]
            b_old_log_probs = old_log_probs[b_idx]
            b_returns = returns[b_idx]
            b_adv = norm_adv[b_idx]
            
            # ponytail: automatic mixed precision FP16 accelerates Turing tensor cores
            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    new_log_probs, entropy = actor.evaluate_action(b_obs, b_mask, b_act)
                    ratio = torch.exp(new_log_probs - b_old_log_probs)
                    surr1 = ratio * b_adv
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv
                    policy_loss = -torch.min(surr1, surr2).mean()
                    entropy_loss = -entropy.mean()
                    actor_loss = policy_loss + ent_coef * entropy_loss
                    
                    new_values = critic(b_state)
                    value_loss = nn.functional.huber_loss(new_values, b_returns)
                    critic_loss = vf_coef * value_loss

                optimizer_actor.zero_grad()
                scaler.scale(actor_loss).backward()
                scaler.unscale_(optimizer_actor)
                nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
                scaler.step(optimizer_actor)
                
                optimizer_critic.zero_grad()
                scaler.scale(critic_loss).backward()
                scaler.unscale_(optimizer_critic)
                nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                scaler.step(optimizer_critic)
                scaler.update()
            else:
                new_log_probs, entropy = actor.evaluate_action(b_obs, b_mask, b_act)
                ratio = torch.exp(new_log_probs - b_old_log_probs)
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                entropy_loss = -entropy.mean()
                actor_loss = policy_loss + ent_coef * entropy_loss

                optimizer_actor.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
                optimizer_actor.step()

                new_values = critic(b_state)
                value_loss = nn.functional.huber_loss(new_values, b_returns)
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


def evaluate_against_baseline(
    eval_env,
    actor: Actor,
    baseline_actor: Actor,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate current training policy (Team 0) vs fixed frozen baseline policy (Team 1).
    
    Returns:
        win_rate: proportion of games won by Team 0
        mean_score: average score achieved by Team 0 (out of 120)
    """
    is_gpu = isinstance(eval_env, BriscolaVectorEnvGPU)
    B = eval_env.num_envs
    eval_env.reset()
    
    with torch.no_grad():
        for _ in range(40):
            if is_gpu:
                curr_p_t = eval_env.get_current_player().long()
                obs_t, _, mask_t = eval_env.get_observations()
            else:
                curr_p = eval_env.get_current_player()
                curr_p_t = torch.from_numpy(curr_p).to(device).long()
                obs_np, _, mask_np = eval_env.get_observations()
                obs_t = torch.from_numpy(obs_np).to(device)
                mask_t = torch.from_numpy(mask_np).to(device)
            
            act_current, _ = actor.get_action(obs_t, mask_t, deterministic=True)
            act_baseline, _ = baseline_actor.get_action(obs_t, mask_t, deterministic=True)
            
            # Team 0 (0 & 2): Current policy | Team 1 (1 & 3): Frozen Baseline
            is_team0_t = (curr_p_t % 2 == 0)
            actions_t = torch.where(is_team0_t, act_current, act_baseline)
            
            if is_gpu:
                eval_env.engine.play_card(actions_t)
            else:
                eval_env.engine.play_card(actions_t.cpu().numpy())
            
    if is_gpu:
        t0_scores_t = eval_env.engine.scores[:, 0].float()
        win_rate = float((t0_scores_t > 60).sum().item()) / float(B)
        mean_score = float(t0_scores_t.mean().item())
    else:
        t0_scores = eval_env.engine.scores[:, 0].astype(np.float32)
        win_rate = float(np.sum(t0_scores > 60)) / float(B)
        mean_score = float(np.mean(t0_scores))
    return win_rate, mean_score


def train(
    num_envs: int = 1024,
    total_iterations: int = 500,
    lr: float = 3e-4,
    batch_size: int = 2048,
    eval_interval: int = 5,
    checkpoint_interval: int = 20,
    save_dir: str = "checkpoints",
    seed: int = 42,
    resume: bool = False,
    baseline_path: str = "checkpoints/baseline_campione_gen1.pt",
    freeze_baseline_iter: int = 5,
    use_gpu_engine: bool = True,
    auto_promote: bool = False,
    promote_threshold: float = 0.53,
) -> None:
    """Main training loop for 4-Player Briscola MAPPO with baseline benchmarking."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[*] Initializing MAPPO Training on device: {device} ({gpu_name})")
    print(f"    Parallel Envs: {num_envs} | Total Iterations: {total_iterations} | Batch Size: {batch_size}")
    print(f"    Steps per iteration: {num_envs * 40} | Eval Interval: {eval_interval} | Checkpoint interval: {checkpoint_interval}")

    os.makedirs(save_dir, exist_ok=True)
    best_actor_path = "best_actor.pt"
    
    if use_gpu_engine and device.type == "cuda":
        print(f"[*] Simulation Engine: Pure PyTorch CUDA Vectorized Engine (Zero CPU-GPU PCIe transfers)")
        env = BriscolaVectorEnvGPU(num_envs=num_envs, device=device)
        eval_env = BriscolaVectorEnvGPU(num_envs=256, device=device)
    else:
        print(f"[*] Simulation Engine: CPU NumPy Vectorized Engine")
        env = BriscolaVectorEnv(num_envs=num_envs, seed=seed)
        eval_env = BriscolaVectorEnv(num_envs=128, seed=999)  # 128 games for low-variance benchmark
    
    actor = Actor().to(device)
    critic = Critic().to(device)
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None
    
    # Setup frozen baseline anchor
    baseline_actor: Optional[Actor] = None
    current_gen = 1
    if baseline_path and "gen" in baseline_path:
        m = re.search(r"gen(\d+)", baseline_path)
        if m:
            current_gen = int(m.group(1))

    if os.path.exists(baseline_path):
        baseline_actor = Actor().to(device)
        baseline_actor.load_state_dict(torch.load(baseline_path, map_location=device, weights_only=True))
        baseline_actor.eval()
        print(f"[+] Loaded frozen baseline anchor (Gen {current_gen}) from: {baseline_path}")
    else:
        print(f"[*] Baseline anchor will be frozen at iteration {freeze_baseline_iter}")
    
    if auto_promote:
        print(f"[*] Auto-Promotion: ENABLED (Target: Win Rate >= {promote_threshold:.1%}, Score > 60.0 vs Gen {current_gen})")
    
    start_iteration = 1
    total_steps = 0
    csv_path = "metrics.csv"
    curves_path = "training_curves.png"
    
    # Resume from existing checkpoint if requested
    if resume and os.path.exists(best_actor_path):
        print(f"[+] Resuming training from existing checkpoint: {best_actor_path}")
        actor.load_state_dict(torch.load(best_actor_path, map_location=device, weights_only=True))
        if os.path.exists(csv_path):
            try:
                with open(csv_path, mode="r", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                    if rows:
                        start_iteration = int(float(rows[-1]["iteration"])) + 1
                        total_steps = int(float(rows[-1]["total_steps"]))
                        print(f"    Resuming from iteration {start_iteration} (total steps so far: {total_steps:,})")
            except Exception:
                pass
    else:
        # Initialize fresh metrics CSV file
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
    
    checkpoint_pool = CheckpointPool(checkpoint_dir=save_dir, device=device)
    
    if not resume:
        checkpoint_pool.save(actor, 0)
    
    best_win_rate = 0.0
    vs_base_win = 0.5
    vs_base_score = 60.0
    start_time = time.perf_counter()
    end_iteration = start_iteration + total_iterations - 1
    
    print("\n" + "=" * 105)
    print(f"{'Iter':>6} | {'FPS':>7} | {'SelfPlay':>8} | {'VsBaseWin':>9} | {'VsBasePts':>9} | {'MeanPts':>8} | {'ValLoss':>8} | {'Entropy':>7} | {'Time':>7}")
    print("=" * 105)
    
    for iteration in range(start_iteration, end_iteration + 1):
        iter_start = time.perf_counter()
        
        # 1. Collect rollouts with trajectory GAE per player
        (
            obs, state, action_mask, actions,
            old_log_probs, returns, advantages,
            metrics
        ) = collect_rollouts(
            env=env,
            actor=actor,
            critic=critic,
            device=device,
            checkpoint_pool=checkpoint_pool,
            league_prob=0.2,
        )
        
        batch_size_n = obs.shape[0]
        total_steps += batch_size_n
        
        # 2. PPO Update with mixed precision & tensor core batching
        loss_info = ppo_update(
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
            batch_size=batch_size,
        )
        
        # 4. Freeze baseline anchor if reached trigger iteration
        if baseline_actor is None and iteration >= freeze_baseline_iter:
            torch.save(actor.state_dict(), baseline_path)
            baseline_actor = Actor().to(device)
            baseline_actor.load_state_dict(torch.load(baseline_path, map_location=device, weights_only=True))
            baseline_actor.eval()
            print(f"\n[★] Froze iteration {iteration} model as Baseline Anchor -> {baseline_path}!")
            
        # 5. Evaluate against frozen baseline anchor (amortized every eval_interval iterations)
        if baseline_actor is not None:
            if iteration == start_iteration or iteration % eval_interval == 0 or iteration == end_iteration:
                vs_base_win, vs_base_score = evaluate_against_baseline(eval_env, actor, baseline_actor, device)
                
                # Auto-promotion across generations
                if auto_promote and iteration > freeze_baseline_iter:
                    if vs_base_win >= promote_threshold and vs_base_score > 60.0:
                        current_gen += 1
                        new_baseline_path = os.path.join(save_dir, f"baseline_campione_gen{current_gen}.pt")
                        torch.save(actor.state_dict(), new_baseline_path)
                        checkpoint_pool.save(actor, iteration)
                        
                        # In-place update of baseline opponent
                        baseline_actor.load_state_dict(actor.state_dict())
                        baseline_actor.eval()
                        
                        print("\n" + "★" * 80)
                        print(f" [👑 AUTO-PROMOTE] Model promoted to Generation {current_gen}!")
                        print(f"     Outperformed Gen {current_gen - 1} with {vs_base_win:.2%} Win Rate ({vs_base_score:.1f} pts)!")
                        print(f"     New Baseline Champion saved to: {new_baseline_path}")
                        print("★" * 80 + "\n")
        else:
            vs_base_win = metrics["win_rate"]
            vs_base_score = metrics["mean_t0_score"]
        
        iter_time = time.perf_counter() - iter_start
        fps = int(batch_size_n / iter_time)
        elapsed = time.perf_counter() - start_time
        
        # Log to CSV
        with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                iteration,
                total_steps,
                f"{elapsed:.2f}",
                fps,
                f"{metrics['win_rate']:.4f}",
                f"{metrics['draw_rate']:.4f}",
                f"{metrics['mean_t0_score']:.2f}",
                f"{vs_base_win:.4f}",
                f"{vs_base_score:.2f}",
                f"{loss_info['policy_loss']:.6f}",
                f"{loss_info['value_loss']:.6f}",
                f"{loss_info['entropy']:.4f}",
            ])
        
        # Checkpoint league pool & update plots
        if iteration % checkpoint_interval == 0:
            checkpoint_pool.save(actor, iteration)
            generate_plots(csv_path=csv_path, output_path=curves_path, show_gui=False)
            
        # Track best model based on performance vs baseline (or self-play win rate)
        bench_score = vs_base_win if baseline_actor is not None else metrics["win_rate"]
        if bench_score >= best_win_rate and iteration >= 5:
            best_win_rate = bench_score
            torch.save(actor.state_dict(), best_actor_path)
            torch.save(actor.state_dict(), os.path.join(save_dir, "best_actor.pt"))
            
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

    # Final save & final plot generation
    torch.save(actor.state_dict(), best_actor_path)
    generate_plots(csv_path=csv_path, output_path=curves_path, show_gui=False)
    print("\n" + "=" * 105)
    print(f" Training complete! Total steps: {total_steps:,} in {time.perf_counter() - start_time:.1f}s")
    print(f" Best Actor model saved to: {os.path.abspath(best_actor_path)}")
    print(f" Training curves chart saved to: {os.path.abspath(curves_path)}")
    print("=" * 105)


if __name__ == "__main__":
    gen_checkpoints = sorted(
        glob.glob("checkpoints/baseline_campione_gen*.pt"),
        key=lambda p: [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', p)]
    )
    if gen_checkpoints:
        default_baseline = gen_checkpoints[-1]
    elif os.path.exists("checkpoints/baseline_bot.pt"):
        default_baseline = "checkpoints/baseline_bot.pt"
    else:
        default_baseline = "checkpoints/baseline_campione_gen1.pt"
    
    parser = argparse.ArgumentParser(description="Train 4-Player Briscola AI with MAPPO")
    parser.add_argument("--num_envs", type=int, default=1024, help="Number of parallel environments (default: 1024)")
    parser.add_argument("--iterations", type=int, default=500, help="Total training iterations (default: 200)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate (default: 3e-4)")
    parser.add_argument("--batch_size", type=int, default=2048, help="PPO minibatch size (default: 2048)")
    parser.add_argument("--eval_interval", type=int, default=5, help="Benchmark vs baseline interval (default: 5)")
    parser.add_argument("--checkpoint_interval", type=int, default=20, help="Checkpoint interval (default: 20)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--resume", action="store_true", help="Resume training from existing best_actor.pt checkpoint")
    parser.add_argument("--baseline_model", type=str, default=default_baseline, help=f"Path to frozen baseline model (default: {default_baseline})")
    parser.add_argument("--freeze_baseline_iter", type=int, default=5, help="Iteration to freeze baseline bot (default: 5)")
    parser.add_argument("--cpu_engine", action="store_true", help="Force CPU NumPy engine instead of default pure GPU CUDA engine")
    parser.add_argument("--auto_promote", action="store_true", help="Automatically promote model to new champion generation when it consistently beats current baseline")
    parser.add_argument("--promote_threshold", type=float, default=0.53, help="Win rate threshold vs baseline required for auto-promotion (default: 0.53)")
    args = parser.parse_args()

    train(
        num_envs=args.num_envs,
        total_iterations=args.iterations,
        lr=args.lr,
        batch_size=args.batch_size,
        eval_interval=args.eval_interval,
        checkpoint_interval=args.checkpoint_interval,
        seed=args.seed,
        resume=args.resume,
        baseline_path=args.baseline_model,
        freeze_baseline_iter=args.freeze_baseline_iter,
        use_gpu_engine=not args.cpu_engine,
        auto_promote=args.auto_promote,
        promote_threshold=args.promote_threshold,
    )
