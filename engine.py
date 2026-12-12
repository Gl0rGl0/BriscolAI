"""engine.py - High-performance vectorized 4-Player Briscola game engine.

Pure NumPy vectorized simulation for 4-player Briscola (2 vs 2 partnership).
Zero object allocation in game loops. Uses compact int8/int16 arrays.
"""

from typing import Tuple, Dict
import numpy as np

# Card constants
# 4 suits: 0: Denari (Coins), 1: Coppe (Cups), 2: Spade (Swords), 3: Bastoni (Clubs)
# 10 cards per suit:
# Rank indices (0-9):
# 0: Asso (Ace)    -> 11 pts, rank strength 9 (highest)
# 1: 2             ->  0 pts, rank strength 0 (lowest)
# 2: 3             -> 10 pts, rank strength 8
# 3: 4             ->  0 pts, rank strength 1
# 4: 5             ->  0 pts, rank strength 2
# 5: 6             ->  0 pts, rank strength 3
# 6: 7             ->  0 pts, rank strength 4
# 7: Fante (8)     ->  2 pts, rank strength 5
# 8: Cavallo (9)   ->  3 pts, rank strength 6
# 9: Re (10)       ->  4 pts, rank strength 7

CARD_POINTS = np.array([11, 0, 10, 0, 0, 0, 0, 2, 3, 4], dtype=np.int16)
CARD_STRENGTH = np.array([9, 0, 8, 1, 2, 3, 4, 5, 6, 7], dtype=np.int8)

# Precomputed lookup tables for all 40 cards (card_id = suit * 10 + rank_idx)
ALL_CARD_SUITS = np.repeat(np.arange(4, dtype=np.int8), 10)
ALL_CARD_POINTS = np.tile(CARD_POINTS, 4)
ALL_CARD_STRENGTHS = np.tile(CARD_STRENGTH, 4)

SUIT_NAMES = ["Denari (Coins)", "Coppe (Cups)", "Spade (Swords)", "Bastoni (Clubs)"]
SUIT_SYMBOLS = ["♦", "♥", "♠", "♣"]
RANK_NAMES = ["Asso", "Due", "Tre", "Quattro", "Cinque", "Sei", "Sette", "Fante", "Cavallo", "Re"]


def card_to_string(card_id: int) -> str:
    """Format card_id (0-39) into human-readable string (e.g., 'Asso di Spade ♠')."""
    if card_id < 0 or card_id >= 40:
        return "None"
    suit = card_id // 10
    rank = card_id % 10
    return f"{RANK_NAMES[rank]} di {SUIT_NAMES[suit].split()[0]} {SUIT_SYMBOLS[suit]}"


class BriscolaEngine:
    """Vectorized state representation for B parallel 4-player Briscola games.
    
    All state is stored in contiguous NumPy arrays of shape (B, ...).
    """

    def __init__(self, num_envs: int = 128, seed: int = 42):
        self.num_envs = num_envs
        self.rng = np.random.default_rng(seed)

        # State tensors:
        # hands: (B, 4, 3) int8 -> card_id (0-39) or -1 if empty
        self.hands = np.full((num_envs, 4, 3), -1, dtype=np.int8)
        # stock: (B, 40) int8 -> remaining deck cards in reverse order (pop from end)
        self.stock = np.zeros((num_envs, 40), dtype=np.int8)
        # stock_ptr: (B,) int8 -> index of top card in stock (0 to 40)
        self.stock_ptr = np.zeros(num_envs, dtype=np.int8)
        # trump_card: (B,) int8 -> card turned face up at bottom of stock
        self.trump_card = np.zeros(num_envs, dtype=np.int8)
        self.trump_suit = np.zeros(num_envs, dtype=np.int8)
        
        # Trick tracking
        # trick_cards: (B, 4) int8 -> cards played in current trick (-1 if not yet played)
        self.trick_cards = np.full((num_envs, 4), -1, dtype=np.int8)
        # trick_players: (B, 4) int8 -> seat index (0-3) that played the card
        self.trick_players = np.full((num_envs, 4), -1, dtype=np.int8)
        # trick_len: (B,) int8 -> how many cards played so far in this trick (0-4)
        self.trick_len = np.zeros(num_envs, dtype=np.int8)
        # lead_player: (B,) int8 -> player who leads current trick
        self.lead_player = np.zeros(num_envs, dtype=np.int8)

        # Scores: (B, 2) int16 -> Team 0 (players 0,2), Team 1 (players 1,3)
        self.scores = np.zeros((num_envs, 2), dtype=np.int16)

        # Discards/seen history: (B, 4, 40) bool -> True if card played by player
        self.discards = np.zeros((num_envs, 4, 40), dtype=bool)

        # Trick counter: (B,) int8 -> 0 to 10 tricks
        self.trick_count = np.zeros(num_envs, dtype=np.int8)
        self.dones = np.zeros(num_envs, dtype=bool)

        # Last resolved trick metadata (useful for CLI/logging)
        self.last_trick_winner = np.full(num_envs, -1, dtype=np.int8)
        self.last_trick_points = np.zeros(num_envs, dtype=np.int16)
        self.last_trick_cards = np.full((num_envs, 4), -1, dtype=np.int8)

        self.reset_all()

    def reset_envs(self, env_indices: np.ndarray) -> None:
        """Reset specified subset of environments."""
        n = len(env_indices)
        if n == 0:
            return

        # Deal decks
        # ponytail: vectorized deck generation using numpy shuffle
        for idx in env_indices:
            deck = np.arange(40, dtype=np.int8)
            self.rng.shuffle(deck)
            
            # Initial hands: 3 cards per player = 12 cards
            # Player 0: deck[0:3], Player 1: deck[3:6], Player 2: deck[6:9], Player 3: deck[9:12]
            self.hands[idx] = deck[:12].reshape(4, 3)
            
            # Remaining stock: 28 cards (deck[12:40])
            # The bottom card (deck[12]) is the face-up trump card
            trump = deck[12]
            self.trump_card[idx] = trump
            self.trump_suit[idx] = ALL_CARD_SUITS[trump]
            
            # Stock contains deck[12:40] with deck[39] on top, deck[12] at bottom
            self.stock[idx, :28] = deck[12:40]
            self.stock_ptr[idx] = 28  # 28 cards left to draw

        # Reset trick state
        self.trick_cards[env_indices] = -1
        self.trick_players[env_indices] = -1
        self.trick_len[env_indices] = 0
        self.lead_player[env_indices] = self.rng.integers(0, 4, size=n, dtype=np.int8)
        self.scores[env_indices] = 0
        self.discards[env_indices] = False
        self.trick_count[env_indices] = 0
        self.dones[env_indices] = False
        self.last_trick_winner[env_indices] = -1
        self.last_trick_points[env_indices] = 0
        self.last_trick_cards[env_indices] = -1

    def reset_all(self) -> None:
        """Reset all environments."""
        self.reset_envs(np.arange(self.num_envs))

    def get_current_player(self) -> np.ndarray:
        """Get the current active player seat (0-3) for all environments."""
        return (self.lead_player + self.trick_len) % 4

    def play_card(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Play a card in each environment.
        
        Args:
            actions: (B,) int array of hand slots (0, 1, or 2) chosen by current players.
            
        Returns:
            rewards: (B, 4) float32 rewards for all 4 players (only non-zero at terminal step)
            dones: (B,) bool indicating if episode terminated
            tricks_completed: (B,) bool indicating if a trick ended this step
        """
        curr_players = self.get_current_player()  # (B,)
        env_idx = np.arange(self.num_envs)
        
        # Selected card from active player's hand
        chosen_cards = self.hands[env_idx, curr_players, actions]  # (B,)
        
        # Remove chosen card from hand (replace with -1)
        self.hands[env_idx, curr_players, actions] = -1
        
        # Record into trick
        step_pos = self.trick_len  # (B,) current position in trick (0, 1, 2, or 3)
        self.trick_cards[env_idx, step_pos] = chosen_cards
        self.trick_players[env_idx, step_pos] = curr_players
        
        # Update discard history
        self.discards[env_idx, curr_players, chosen_cards] = True
        
        # Increment trick length
        self.trick_len += 1
        
        # Check completed tricks
        completed_mask = (self.trick_len == 4)
        rewards = np.zeros((self.num_envs, 4), dtype=np.float32)
        
        if np.any(completed_mask):
            self._resolve_tricks(completed_mask)
            
            # Check terminal condition (all 10 tricks done)
            finished_mask = (self.trick_count == 10) & (~self.dones)
            if np.any(finished_mask):
                self.dones[finished_mask] = True
                
                # Terminal team reward: (team_score - 60) / 60.0 in range [-1.0, 1.0]
                t0_pts = self.scores[finished_mask, 0].astype(np.float32)
                t1_pts = self.scores[finished_mask, 1].astype(np.float32)
                
                r0 = (t0_pts - 60.0) / 60.0
                r1 = (t1_pts - 60.0) / 60.0
                
                # Team 0: seats 0 & 2; Team 1: seats 1 & 3
                rewards[finished_mask, 0] = r0
                rewards[finished_mask, 2] = r0
                rewards[finished_mask, 1] = r1
                rewards[finished_mask, 3] = r1

        return rewards, self.dones.copy(), completed_mask

    def _resolve_tricks(self, mask: np.ndarray) -> None:
        """Resolve completed 4-card tricks for masked environments."""
        env_indices = np.where(mask)[0]
        if len(env_indices) == 0:
            return
            
        t_cards = self.trick_cards[env_indices]      # (M, 4)
        t_players = self.trick_players[env_indices]  # (M, 4)
        trumps = self.trump_suit[env_indices]        # (M,)
        
        card_suits = ALL_CARD_SUITS[t_cards]          # (M, 4)
        card_strengths = ALL_CARD_STRENGTHS[t_cards]  # (M, 4)
        card_points = ALL_CARD_POINTS[t_cards]        # (M, 4)
        
        lead_suits = card_suits[:, 0]                 # (M,)
        
        # Determine winning card among the 4 played
        # A card is effective if it is trump, or if no trump was played and it matches lead suit
        is_trump = (card_suits == trumps[:, None])    # (M, 4)
        has_trump = np.any(is_trump, axis=1)          # (M,)
        
        # Effective strength matrix:
        # If any trump played: trump cards get strength (0-9), non-trump cards get -1
        # If no trump played: cards matching lead suit get strength (0-9), others get -1
        effective_strengths = np.full_like(card_strengths, -1)
        
        # Environments with at least one trump
        trump_env = np.where(has_trump)[0]
        if len(trump_env) > 0:
            effective_strengths[trump_env] = np.where(
                is_trump[trump_env],
                card_strengths[trump_env],
                -1
            )
            
        # Environments with no trump
        no_trump_env = np.where(~has_trump)[0]
        if len(no_trump_env) > 0:
            matches_lead = (card_suits[no_trump_env] == lead_suits[no_trump_env, None])
            effective_strengths[no_trump_env] = np.where(
                matches_lead,
                card_strengths[no_trump_env],
                -1
            )
            
        # Trick winner is card with highest effective strength
        winner_pos = np.argmax(effective_strengths, axis=1)  # (M,)
        winner_player = t_players[np.arange(len(env_indices)), winner_pos]  # (M,)
        
        # Points scored in this trick
        trick_pts = np.sum(card_points, axis=1)  # (M,)
        
        # Save last trick info
        self.last_trick_winner[env_indices] = winner_player
        self.last_trick_points[env_indices] = trick_pts
        self.last_trick_cards[env_indices] = t_cards
        
        # Add to winning team: Team 0 = [0, 2], Team 1 = [1, 3]
        team_id = winner_player % 2  # 0 or 1
        self.scores[env_indices, team_id] += trick_pts
        
        # Winner leads next trick
        self.lead_player[env_indices] = winner_player
        self.trick_count[env_indices] += 1
        
        # Draw cards if stock is not empty
        # Drawing order: Winner first, then clockwise
        # Each player draws 1 card
        self._replenish_hands(env_indices, winner_player)
        
        # Reset trick table
        self.trick_cards[env_indices] = -1
        self.trick_players[env_indices] = -1
        self.trick_len[env_indices] = 0

    def _replenish_hands(self, env_indices: np.ndarray, winners: np.ndarray) -> None:
        """Replenish hands from stock for players starting with trick winner, clockwise."""
        # For each env, if stock_ptr >= 4, draw 4 cards
        # If stock_ptr == 0, no cards to draw
        has_stock = self.stock_ptr[env_indices] >= 4
        envs_with_stock = env_indices[has_stock]
        winners_with_stock = winners[has_stock]
        
        if len(envs_with_stock) == 0:
            # Shift hands to fill empty gaps so remaining cards are always left-aligned (0, 1)
            # ponytail: compact hand packing simplifies action masks and network representation
            self._compact_hands(env_indices)
            return
            
        for env, winner in zip(envs_with_stock, winners_with_stock):
            ptr = self.stock_ptr[env]
            # Draw 4 cards: stock[env, ptr-1], ptr-2, ptr-3, ptr-4
            # Order: winner, (winner+1)%4, (winner+2)%4, (winner+3)%4
            for i in range(4):
                p = (winner + i) % 4
                ptr -= 1
                new_card = self.stock[env, ptr]
                # Insert into the empty slot in hand (where card is -1)
                empty_slot = np.where(self.hands[env, p] == -1)[0][0]
                self.hands[env, p, empty_slot] = new_card
            self.stock_ptr[env] = ptr
            
        # For envs where stock is exhausted, compact hand slots
        self._compact_hands(env_indices)

    def _compact_hands(self, env_indices: np.ndarray) -> None:
        """Compact player hands so non-empty cards come first (e.g. [card, -1, -1])."""
        # For each env and player, sort descending so valid cards (>=0) come before -1
        # ponytail: simple sort keeps active hand slots contiguous at index 0, 1
        h = self.hands[env_indices]  # (M, 4, 3)
        h.sort(axis=2)               # -1 comes first in ascending, so flip
        self.hands[env_indices] = h[:, :, ::-1]
