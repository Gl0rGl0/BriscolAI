"""test_level1_bench.py - Benchmark script for Level 1 optimizations.

Tests:
1. batch_size = 2048
2. torch.amp.autocast('cuda') with GradScaler
3. eval_interval = 10
"""

import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from environment import BriscolaVectorEnv
from models import Actor, Critic
from train import collect_rollouts, CheckpointPool


def ppo_update_level1(
    actor: Actor,
    critic: Critic,
    optimizer_actor: optim.Optimizer,
    optimizer_critic: optim.Optimizer,
    scaler: torch.amp.GradScaler,
    obs: torch.Tensor,
    state: torch.Tensor,
    action_mask: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    returns: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
    ent_coef: float = 0.01,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    num_epochs: int = 4,
    batch_size: int = 2048,
) -> float:
    dataset_size = obs.shape[0]
    adv_mean = advantages.mean()
    adv_std = advantages.std() + 1e-8
    norm_adv = (advantages - adv_mean) / adv_std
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
            
            with torch.amp.autocast('cuda'):
                new_log_probs, entropy = actor.evaluate_action(b_obs, b_mask, b_act)
                ratio = torch.exp(new_log_probs - b_old_log_probs)
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                actor_loss = policy_loss - ent_coef * entropy.mean()
                
                new_values = critic(b_state)
                critic_loss = vf_coef * nn.functional.huber_loss(new_values, b_returns)
            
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


def run_benchmark(num_envs=512, iterations=10):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Level 1 Benchmark on {device} ({torch.cuda.get_device_name(0)})")
    print(f"    Envs: {num_envs} | Steps/iter: {num_envs * 40} | Iterations: {iterations}")
    
    env = BriscolaVectorEnv(num_envs=num_envs, seed=42)
    actor = Actor().to(device)
    critic = Critic().to(device)
    opt_a = optim.Adam(actor.parameters(), lr=3e-4, eps=1e-5)
    opt_c = optim.Adam(critic.parameters(), lr=3e-4, eps=1e-5)
    scaler = torch.amp.GradScaler('cuda')
    pool = CheckpointPool(checkpoint_dir="checkpoints", device=device)
    
    fps_list = []
    
    # Warmup
    print("[*] Warming up...")
    res = collect_rollouts(env, actor, critic, device, pool, league_prob=0.0)
    ppo_update_level1(actor, critic, opt_a, opt_c, scaler, *res[:7], batch_size=2048)
    torch.cuda.synchronize()
    print("[+] Warmup complete. Running timed benchmark...")
    
    t_start = time.perf_counter()
    for it in range(1, iterations + 1):
        t0 = time.perf_counter()
        obs, state, mask, acts, logp, rets, advs, metrics = collect_rollouts(
            env, actor, critic, device, pool, league_prob=0.0
        )
        ppo_update_level1(actor, critic, opt_a, opt_c, scaler, obs, state, mask, acts, logp, rets, advs, batch_size=2048)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        fps = int((num_envs * 40) / dt)
        fps_list.append(fps)
        print(f"  Iter {it:2d}: {fps:6d} FPS ({dt*1000:.1f}ms per iter)")
        
    t_total = time.perf_counter() - t_start
    avg_fps = np.mean(fps_list)
    print(f"\n[★] Level 1 Average FPS: {avg_fps:.0f} (Peak: {max(fps_list):.0f} FPS)")
    print(f"    Total elapsed: {t_total:.2f}s for {num_envs * 40 * iterations:,} steps")


if __name__ == "__main__":
    run_benchmark(num_envs=512, iterations=10)
