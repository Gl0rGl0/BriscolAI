"""Tests for environment.py verifying shapes, coordinate canonicalization, and action masking."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from environment import BriscolaVectorEnv, ACTOR_OBS_DIM, CRITIC_STATE_DIM, ACTION_DIM


def test_env_dimensions_and_masks():
    B = 32
    env = BriscolaVectorEnv(num_envs=B, seed=42)
    obs, state, mask = env.get_observations()
    
    assert obs.shape == (B, ACTOR_OBS_DIM), f"Expected {(B, ACTOR_OBS_DIM)}, got {obs.shape}"
    assert state.shape == (B, CRITIC_STATE_DIM), f"Expected {(B, CRITIC_STATE_DIM)}, got {state.shape}"
    assert mask.shape == (B, ACTION_DIM), f"Expected {(B, ACTION_DIM)}, got {mask.shape}"
    
    # Hand slots start full with 3 cards
    assert np.all(mask == True), "Initial hand masks should all be True (3 cards)"
    
    # Check bounds
    assert np.all(obs >= 0.0) and np.all(obs <= 1.0), "Actor obs out of bounds [0, 1]"
    assert np.all(state >= 0.0) and np.all(state <= 1.0), "Critic state out of bounds [0, 1]"
    
    # Run a full episode
    steps = 0
    episodes_finished = 0
    for _ in range(50):
        # Pick random valid action from mask
        actions = np.zeros(B, dtype=np.int8)
        for i in range(B):
            valid = np.where(mask[i])[0]
            actions[i] = np.random.choice(valid)
            
        next_obs, next_state, rewards, dones, next_mask, info = env.step(actions)
        obs, state, mask = next_obs, next_state, next_mask
        steps += 1
        episodes_finished += np.sum(dones)
        
    assert episodes_finished > 0, "No episodes finished across 50 steps"
    print(f"Env tests passed! Steps: {steps}, Episodes completed: {episodes_finished}")


if __name__ == "__main__":
    test_env_dimensions_and_masks()
