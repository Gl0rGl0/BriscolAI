"""test_level3_bench.py - Benchmark script for Level 3 Pure CUDA End-to-End Simulation."""

import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from environment_gpu import BriscolaVectorEnvGPU
from models import Actor, Critic
from environment import ACTOR_OBS_DIM, CRITIC_STATE_DIM, ACTION_DIM
from test_level1_bench import ppo_update_level1


def collect_rollouts_gpu(env: BriscolaVectorEnvGPU, actor: Actor, critic: Critic):
    B = env.num_envs
    device = env.device
    env.reset()
    
    buf_obs = torch.zeros((10, 4, B, ACTOR_OBS_DIM), dtype=torch.float32, device=device)
    buf_state = torch.zeros((10, 4, B, CRITIC_STATE_DIM), dtype=torch.float32, device=device)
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
            
            buf_obs[trick_idx, curr_p, batch_idx] = obs_t
            buf_state[trick_idx, curr_p, batch_idx] = state_t
            buf_mask[trick_idx, curr_p, batch_idx] = mask_t
            buf_actions[trick_idx, curr_p, batch_idx] = actions_t
            buf_logprobs[trick_idx, curr_p, batch_idx] = log_probs_t
            buf_values[trick_idx, curr_p, batch_idx] = values_t
            
            # Step purely on GPU (0 PCIe transfers)
            env.engine.play_card(actions_t)

    # Terminal team return at trick 9
    t0_scores = env.engine.scores[:, 0].float()
    t1_scores = env.engine.scores[:, 1].float()
    
    r0 = (t0_scores - 60.0) / 60.0
    r1 = (t1_scores - 60.0) / 60.0
    
    t0_win = (t0_scores > 60.0)
    t1_win = (t1_scores > 60.0)
    bonus0 = torch.where(t0_win, 0.5, torch.where(t1_win, -0.5, 0.0))
    bonus1 = torch.where(t1_win, 0.5, torch.where(t0_win, -0.5, 0.0))
    
    for p in range(4):
        buf_dones[9, p, :] = True
        if p % 2 == 0:
            buf_rewards[9, p, :] = r0 + bonus0
        else:
            buf_rewards[9, p, :] = r1 + bonus1

    # GAE on GPU
    from train import compute_gae
    advantages, returns = compute_gae(buf_rewards, buf_values, buf_dones)
    
    N = 10 * 4 * B
    return (
        buf_obs.view(N, ACTOR_OBS_DIM),
        buf_state.view(N, CRITIC_STATE_DIM),
        buf_mask.view(N, ACTION_DIM),
        buf_actions.view(N),
        buf_logprobs.view(N),
        returns.view(N),
        advantages.view(N),
    )


def run_benchmark(num_envs=2048, iterations=10):
    device = torch.device('cuda')
    print(f"[*] Level 3 (Pure CUDA End-to-End) Benchmark on {torch.cuda.get_device_name(0)}")
    print(f"    Envs: {num_envs} | Steps/iter: {num_envs * 40} | Iterations: {iterations}")
    
    env = BriscolaVectorEnvGPU(num_envs=num_envs, device=device)
    actor = Actor().to(device)
    critic = Critic().to(device)
    opt_a = optim.Adam(actor.parameters(), lr=3e-4, eps=1e-5)
    opt_c = optim.Adam(critic.parameters(), lr=3e-4, eps=1e-5)
    scaler = torch.amp.GradScaler('cuda')
    
    # Warmup
    res = collect_rollouts_gpu(env, actor, critic)
    ppo_update_level1(actor, critic, opt_a, opt_c, scaler, *res, batch_size=4096)
    torch.cuda.synchronize()
    
    fps_list = []
    t_start = time.perf_counter()
    for it in range(1, iterations + 1):
        t0 = time.perf_counter()
        res = collect_rollouts_gpu(env, actor, critic)
        ppo_update_level1(actor, critic, opt_a, opt_c, scaler, *res, batch_size=4096)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        fps = int((num_envs * 40) / dt)
        fps_list.append(fps)
        print(f"  Iter {it:2d}: {fps:7d} FPS ({dt*1000:.1f}ms per iter)")
        
    t_total = time.perf_counter() - t_start
    avg_fps = np.mean(fps_list)
    print(f"\n[★] Level 3 Pure CUDA Average FPS: {avg_fps:,.0f} (Peak: {max(fps_list):,.0f} FPS)")
    print(f"    Total elapsed: {t_total:.2f}s for {num_envs * 40 * iterations:,} steps")


if __name__ == "__main__":
    run_benchmark(num_envs=2048, iterations=10)
