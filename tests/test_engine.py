import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import BriscolaEngine, ALL_CARD_POINTS, CARD_STRENGTH, card_to_string


def test_deck_points_and_strengths():
    assert len(ALL_CARD_POINTS) == 40
    assert np.sum(ALL_CARD_POINTS) == 120
    # Ace=11, 3=10, King=4, Horse=3, Jack=2 -> 30 per suit * 4 = 120
    for suit in range(4):
        suit_pts = ALL_CARD_POINTS[suit * 10 : (suit + 1) * 10]
        assert np.sum(suit_pts) == 30


def test_engine_full_random_games():
    num_envs = 64
    engine = BriscolaEngine(num_envs=num_envs, seed=123)
    
    # Run games to completion
    total_steps = 0
    while not np.all(engine.dones):
        curr_players = engine.get_current_player()
        
        # Valid actions: pick any slot where hand[env, player, slot] != -1
        # Hand slots are compacted so slot 0 is always valid if hand not empty
        env_idx = np.arange(num_envs)
        hand_masks = engine.hands[env_idx, curr_players] != -1
        
        # Choose a random valid slot for each env
        actions = np.zeros(num_envs, dtype=np.int8)
        for i in range(num_envs):
            valid_slots = np.where(hand_masks[i])[0]
            if len(valid_slots) > 0:
                actions[i] = np.random.choice(valid_slots)
            else:
                actions[i] = 0
                
        rewards, dones, trick_completed = engine.play_card(actions)
        total_steps += 1
        
    # Check that all games finished in exactly 40 steps (10 tricks * 4 cards)
    assert total_steps == 40, f"Expected 40 steps, got {total_steps}"
    
    # Check total points sum to 120 for every env
    total_scores = engine.scores.sum(axis=1)
    assert np.all(total_scores == 120), f"Scores do not sum to 120: {total_scores}"
    
    # Check that discards cover all 40 cards per env
    # Each player's discards sum: total discards across 4 players = 40 cards
    all_discards = engine.discards.sum(axis=(1, 2))
    assert np.all(all_discards == 40), f"Discards do not equal 40: {all_discards}"
    
    # Check terminal rewards
    # Team 0: (score0 - 60) / 60
    # Team 1: (score1 - 60) / 60
    # Sum of team rewards should be 0 (zero-sum)
    t0_rewards = (engine.scores[:, 0] - 60.0) / 60.0
    t1_rewards = (engine.scores[:, 1] - 60.0) / 60.0
    np.testing.assert_allclose(t0_rewards + t1_rewards, 0.0, atol=1e-5)
    print("All engine tests passed successfully!")


if __name__ == "__main__":
    test_deck_points_and_strengths()
    test_engine_full_random_games()
