"""environment_level2.py - Optimized Vectorized Briscola environment with zero-GC in-place buffers.

Level 2 Optimization:
Pre-allocates actor_obs and critic_state arrays once in contiguous memory.
Fills observations in-place, eliminating thousands of heap allocations and GC cycles per second.
"""

from typing import Tuple, Dict, Any
import numpy as np
from engine import BriscolaEngine
from environment import ACTOR_OBS_DIM, CRITIC_STATE_DIM, ACTION_DIM


class BriscolaVectorEnvLevel2:
    """Vectorized Environment with zero-allocation in-place observation buffers."""

    def __init__(self, num_envs: int = 128, seed: int = 42):
        self.num_envs = num_envs
        self.engine = BriscolaEngine(num_envs=num_envs, seed=seed)
        self.actor_obs_dim = ACTOR_OBS_DIM
        self.critic_state_dim = CRITIC_STATE_DIM
        self.action_dim = ACTION_DIM

        # Pre-allocated contiguous buffers
        self._obs_buf = np.zeros((num_envs, ACTOR_OBS_DIM), dtype=np.float32)
        self._state_buf = np.zeros((num_envs, CRITIC_STATE_DIM), dtype=np.float32)
        self._mask_buf = np.zeros((num_envs, ACTION_DIM), dtype=bool)

        # Temporary work arrays to avoid re-allocations
        self._trick_table_work = np.zeros((num_envs, 3, 40), dtype=np.float32)
        self._rel_hands_work = np.zeros((num_envs, 4, 40), dtype=np.float32)
        self._rel_discards_work = np.zeros((num_envs, 4, 40), dtype=np.float32)
        self._env_idx = np.arange(num_envs)

    def reset(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reset all environments and return (obs, state, action_mask)."""
        self.engine.reset_all()
        return self.get_observations()

    def get_current_player(self) -> np.ndarray:
        return self.engine.get_current_player()

    def get_observations(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """In-place observation and state writing without heap allocations."""
        B = self.num_envs
        env_idx = self._env_idx
        curr_p = self.engine.get_current_player()  # (B,)

        # Zero working buffers
        self._obs_buf.fill(0.0)
        self._state_buf.fill(0.0)
        self._trick_table_work.fill(0.0)
        self._rel_hands_work.fill(0.0)
        self._rel_discards_work.fill(0.0)

        # 1. Action Mask (B, 3)
        curr_hand = self.engine.hands[env_idx, curr_p]
        np.greater_equal(curr_hand, 0, out=self._mask_buf)

        # 2. Hand multi-hot -> write to _obs_buf[:, 0:40]
        hand_slice = self._obs_buf[:, 0:40]
        for slot in range(3):
            c = curr_hand[:, slot]
            valid = c >= 0
            hand_slice[env_idx[valid], c[valid]] = 1.0

        # 3. Trump card one-hot -> _obs_buf[:, 40:80] and _state_buf[:, 160:200]
        trump_slice_obs = self._obs_buf[:, 40:80]
        trump_slice_obs[env_idx, self.engine.trump_card] = 1.0
        self._state_buf[:, 160:200] = trump_slice_obs

        # 4. Current trick table
        t_len = self.engine.trick_len
        for k in range(3):
            has_k = t_len > k
            if np.any(has_k):
                c = self.engine.trick_cards[has_k, k]
                dest_slot = (3 - t_len[has_k] + k)
                self._trick_table_work[env_idx[has_k], dest_slot, c] = 1.0
        trick_table_flat = self._trick_table_work.reshape(B, 120)
        self._obs_buf[:, 80:200] = trick_table_flat
        self._state_buf[:, 200:320] = trick_table_flat

        # 5. Role / Seat order in current trick -> _obs_buf[:, 200:204] and _state_buf[:, 320:324]
        seat_order_obs = self._obs_buf[:, 200:204]
        seat_order_obs[env_idx, t_len] = 1.0
        self._state_buf[:, 320:324] = seat_order_obs

        # 6. Discard history per relative seat
        for rel_k in range(4):
            abs_p = (curr_p + rel_k) % 4
            self._rel_discards_work[:, rel_k, :] = self.engine.discards[env_idx, abs_p, :]
        rel_discards_flat = self._rel_discards_work.reshape(B, 160)
        self._obs_buf[:, 204:364] = rel_discards_flat
        self._state_buf[:, 324:484] = rel_discards_flat

        # 7. Scalar metrics: stock ratio and scores
        stock_ratio = self.engine.stock_ptr.astype(np.float32) / 40.0
        self._obs_buf[:, 364] = stock_ratio
        self._state_buf[:, 524] = stock_ratio

        self_score = self.engine.scores[env_idx, curr_p % 2].astype(np.float32) / 120.0
        opp_score = self.engine.scores[env_idx, (curr_p + 1) % 2].astype(np.float32) / 120.0
        self._obs_buf[:, 365] = self_score
        self._obs_buf[:, 366] = opp_score
        self._state_buf[:, 525] = self_score
        self._state_buf[:, 526] = opp_score

        # Critic global state parts:
        # All 4 hands
        for rel_k in range(4):
            abs_p = (curr_p + rel_k) % 4
            p_hands = self.engine.hands[env_idx, abs_p]
            for slot in range(3):
                c = p_hands[:, slot]
                valid = c >= 0
                self._rel_hands_work[env_idx[valid], rel_k, c[valid]] = 1.0
        self._state_buf[:, 0:160] = self._rel_hands_work.reshape(B, 160)

        # Stock composition
        in_hands = self._rel_hands_work.sum(axis=1)
        in_discards = self._rel_discards_work.sum(axis=1)
        in_table = self._trick_table_work.sum(axis=1)
        stock_comp = np.clip(1.0 - (in_hands + in_discards + in_table), 0.0, 1.0)
        self._state_buf[:, 484:524] = stock_comp

        return self._obs_buf, self._state_buf, self._mask_buf
