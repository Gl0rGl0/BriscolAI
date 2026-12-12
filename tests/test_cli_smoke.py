"""Smoke test for play_cli.py logic without blocking user inputs."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import numpy as np
from environment import BriscolaVectorEnv
from models import Actor
from play_cli import select_rule_based_action, format_card


def test_cli_components():
    # Test card formatting
    for card_id in [0, 1, 2, 9, 10, 19, 20, 29, 30, 39]:
        formatted = format_card(card_id)
        assert len(formatted) > 0
        
    # Test single env stepping with model
    env = BriscolaVectorEnv(num_envs=1, seed=99)
    actor = Actor()
    obs, state, mask = env.reset()
    
    steps = 0
    while not env.engine.dones[0]:
        curr_p = env.engine.get_current_player()[0]
        if curr_p == 0:
            # Simulated human chooses first valid card
            hand = env.engine.hands[0, 0]
            valid_slots = np.where(hand >= 0)[0]
            action = int(valid_slots[0])
        else:
            # AI action
            obs_t = torch.from_numpy(obs)
            mask_t = torch.from_numpy(mask)
            with torch.no_grad():
                act_t, _ = actor.get_action(obs_t, mask_t, deterministic=True)
                action = int(act_t.item())
                
        actions_arr = np.array([action], dtype=np.int8)
        rewards, dones, trick_completed = env.engine.play_card(actions_arr)
        obs, state, mask = env.get_observations()
        steps += 1
        
    assert steps == 40, f"Expected 40 steps, got {steps}"
    assert env.engine.scores[0].sum() == 120, "Total scores must equal 120"
    print("CLI components smoke test passed successfully!")


if __name__ == "__main__":
    test_cli_components()
