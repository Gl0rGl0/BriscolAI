"""Tests for models.py verifying Actor action masking, Critic outputs, and gradient flow."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from models import Actor, Critic
from environment import ACTOR_OBS_DIM, CRITIC_STATE_DIM, ACTION_DIM


def test_models():
    B = 16
    actor = Actor()
    critic = Critic()
    
    dummy_obs = torch.randn(B, ACTOR_OBS_DIM)
    dummy_state = torch.randn(B, CRITIC_STATE_DIM)
    
    # Create action mask where slot 2 is illegal for first 8 items
    mask = torch.ones(B, ACTION_DIM, dtype=torch.bool)
    mask[:8, 2] = False
    
    # Test Actor
    actions, log_probs = actor.get_action(dummy_obs, mask)
    assert actions.shape == (B,)
    assert log_probs.shape == (B,)
    # Verify slot 2 was never selected when masked False
    assert not torch.any(actions[:8] == 2), "Illegal action was selected!"
    
    # Test evaluation
    eval_log_probs, entropy = actor.evaluate_action(dummy_obs, mask, actions)
    assert torch.allclose(log_probs, eval_log_probs)
    assert entropy.shape == (B,)
    
    # Test Critic
    values = critic(dummy_state)
    assert values.shape == (B,)
    
    # Test backward pass
    loss = -eval_log_probs.mean() + values.mean()
    loss.backward()
    
    for p in actor.parameters():
        assert p.grad is not None
    for p in critic.parameters():
        assert p.grad is not None
        
    print("Models test passed successfully!")


if __name__ == "__main__":
    test_models()
