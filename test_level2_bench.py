"""test_level2_bench.py - Benchmark script for Level 1 + Level 2 combined."""

import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from environment_level2 import BriscolaVectorEnvLevel2
from models import Actor, Critic
from train import CheckpointPool
from test_level1_bench import ppo_update_level1


def collect_rollouts_level2(env, actor, critic, device):
    B = env.num_envs
    env.reset()
    
    # Pre-allocated rollout tensors
    from environment import ACTOR_OBS_DIM, CRITIC_STATE_DIM, ACTION_DIM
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
            curr_p = env.get_current_player()
            curr_p_t = torch.from_numpy(curr_p).to(device).long()
            
            obs_np, state_np, mask_np = env.get_observations()
            obs_t = torch.from_numpy(obs_np).to(device)
            state_t = torch.from_numpy(state_np).to(device)
            mask_t = torch.from_numpy(mask_np).to(device)
            
            actions_t, log_probs_t = actor.get_action(obs_t, mask_t)
            values_t = critic(state_t)
            
            buf_obs[trick_idx, curr_p_t, batch_idx] = obs_t
            buf_state[trick_idx, curr_p_t, batch_idx] = state_t
            buf_mask[trick_idx, curr_p_t, batch_idx] = mask_t
            buf_actions[trick_idx, curr_p_t, batch_idx] = actions_t
            buf_logprobs[trick_idx, curr_p_t, batch_idx] = log_probs_t
            buf_values[trick_idx, curr_p_t, batch_idx] = values_t
            
            env.engine.play_card(actions_t.cpu().numpy())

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


def run_benchmark(num_envs=512, iterations=10):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Level 1 + Level 2 Benchmark on {device} ({torch.cuda.get_device_name(0)})")
    print(f"    Envs: {num_envs} | Steps/iter: {num_envs * 40} | Iterations: {iterations}")
    
    env = BriscolaVectorEnvLevel2(num_envs=num_envs, seed=42)
    actor = Actor().to(device)
    critic = Critic().to(device)
    opt_a = optim.Adam(actor.parameters(), lr=3e-4, eps=1e-5)
    opt_c = optim.Adam(critic.parameters(), lr=3e-4, eps=1e-5)
    scaler = torch.amp.GradScaler('cuda')
    
    # Warmup
    res = collect_rollouts_level2(env, actor, critic, device)
    ppo_update_level1(actor, critic, opt_a, opt_c, scaler, *res, batch_size=2048)
    torch.cuda.synchronize()
    
    fps_list = []
    t_start = time.perf_counter()
    for it in range(1, iterations + 1):
        t0 = time.perf_counter()
        res = collect_rollouts_level2(env, actor, critic, device)
        ppo_update_level1(actor, critic, opt_a, opt_c, scaler, *res, batch_size=2048)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        fps = int((num_envs * 40) / dt)
        fps_list.append(fps)
        print(f"  Iter {it:2d}: {fps:6d} FPS ({dt*1000:.1f}ms per iter)")
        
    t_total = time.perf_counter() - t_start
    avg_fps = np.mean(fps_list)
    print(f"\n[★] Level 2 Average FPS: {avg_fps:.0f} (Peak: {max(fps_list):.0f} FPS)")
    print(f"    Total elapsed: {t_total:.2f}s for {num_envs * 40 * iterations:,} steps")


if __name__ == "__main__":
    run_benchmark(num_envs=512, iterations=10)
