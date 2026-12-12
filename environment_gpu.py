"""environment_gpu.py - Pure PyTorch CUDA Briscola Environment.

Eliminates all CPU <-> GPU roundtrips.
Observations and states are constructed directly in GPU VRAM as torch.Tensor.
"""

from typing import Tuple
import torch
from engine_gpu import BriscolaGPUEngine
from environment import ACTOR_OBS_DIM, CRITIC_STATE_DIM, ACTION_DIM


class BriscolaVectorEnvGPU:
    """End-to-End Pure CUDA Vectorized Environment."""

    def __init__(self, num_envs: int = 1024, device: torch.device = torch.device("cuda")):
        self.num_envs = num_envs
        self.device = device
        self.engine = BriscolaGPUEngine(num_envs=num_envs, device=device)
        self.batch_idx = self.engine.batch_idx

    def reset(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.engine.reset_all()
        return self.get_observations()

    def get_current_player(self) -> torch.Tensor:
        return self.engine.get_current_player()

    def get_observations(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = self.num_envs
        device = self.device
        batch_idx = self.batch_idx
        curr_p = self.engine.get_current_player()  # (B,)

        # 1. Action Mask (B, 3)
        curr_hand = self.engine.hands[batch_idx, curr_p.long()]
        action_mask = curr_hand >= 0

        # 2. Hand multi-hot (B, 40)
        hand_multi_hot = torch.zeros((B, 40), dtype=torch.float32, device=device)
        for slot in range(3):
            c = curr_hand[:, slot]
            valid = c >= 0
            hand_multi_hot[batch_idx[valid], c[valid].long()] = 1.0

        # 3. Trump card one-hot (B, 40)
        trump_one_hot = torch.zeros((B, 40), dtype=torch.float32, device=device)
        trump_one_hot[batch_idx, self.engine.trump_card.long()] = 1.0

        # 4. Current trick table (B, 3, 40)
        trick_table = torch.zeros((B, 3, 40), dtype=torch.float32, device=device)
        t_len = self.engine.trick_len
        for k in range(3):
            has_k = t_len > k
            if has_k.any():
                c = self.engine.trick_cards[has_k, k]
                dest_slot = (3 - t_len[has_k] + k).long()
                trick_table[batch_idx[has_k], dest_slot, c.long()] = 1.0
        trick_table_flat = trick_table.view(B, 120)

        # 5. Role / Seat order in current trick (B, 4)
        seat_order_one_hot = torch.zeros((B, 4), dtype=torch.float32, device=device)
        seat_order_one_hot[batch_idx, t_len.long()] = 1.0

        # 6. Discard history per relative seat (B, 4, 40)
        rel_discards = torch.zeros((B, 4, 40), dtype=torch.float32, device=device)
        for rel_k in range(4):
            abs_p = (curr_p + rel_k) % 4
            rel_discards[:, rel_k] = self.engine.discards[batch_idx, abs_p.long()].float()
        rel_discards_flat = rel_discards.view(B, 160)

        # 7. Scalar metrics: stock ratio and scores
        stock_ratio = (self.engine.stock_ptr.float() / 40.0).unsqueeze(1)
        self_score = (self.engine.scores[batch_idx, (curr_p % 2).long()].float() / 120.0).unsqueeze(1)
        opp_score = (self.engine.scores[batch_idx, ((curr_p + 1) % 2).long()].float() / 120.0).unsqueeze(1)
        scores_ratio = torch.cat([self_score, opp_score], dim=1)

        # Assemble Actor observation (B, 367)
        actor_obs = torch.cat([
            hand_multi_hot,
            trump_one_hot,
            trick_table_flat,
            seat_order_one_hot,
            rel_discards_flat,
            stock_ratio,
            scores_ratio
        ], dim=1)

        # Critic global state
        rel_all_hands = torch.zeros((B, 4, 40), dtype=torch.float32, device=device)
        for rel_k in range(4):
            abs_p = (curr_p + rel_k) % 4
            p_hands = self.engine.hands[batch_idx, abs_p.long()]
            for slot in range(3):
                c = p_hands[:, slot]
                valid = c >= 0
                rel_all_hands[batch_idx[valid], rel_k, c[valid].long()] = 1.0
        rel_all_hands_flat = rel_all_hands.view(B, 160)

        in_hands = rel_all_hands.sum(dim=1)
        in_discards = rel_discards.sum(dim=1)
        in_table = trick_table.sum(dim=1)
        stock_comp = torch.clamp(1.0 - (in_hands + in_discards + in_table), 0.0, 1.0)

        critic_state = torch.cat([
            rel_all_hands_flat,
            trump_one_hot,
            trick_table_flat,
            seat_order_one_hot,
            rel_discards_flat,
            stock_comp,
            stock_ratio,
            scores_ratio
        ], dim=1)

        return actor_obs, critic_state, action_mask


class BriscolaVectorEnvGPU_V2(BriscolaVectorEnvGPU):
    """End-to-End Pure CUDA Vectorized Environment with V2 Feature Engineering.
    
    Actor observation dimension: 394 (367 base + 9 trick context + 18 card semantics)
    Critic global state dimension: 554 (527 base + 9 trick context + 18 card semantics)
    """

    def get_observations(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        actor_base, critic_base, action_mask = super().get_observations()
        
        B = self.num_envs
        device = self.device
        batch_idx = self.batch_idx
        curr_p = self.engine.get_current_player()
        
        # 1. Trick context (9 floats)
        t_cards = self.engine.trick_cards.long()
        valid_cards = t_cards >= 0
        safe_cards = torch.clamp(t_cards, min=0)
        card_pts = torch.where(
            valid_cards,
            self.engine.card_points[safe_cards],
            torch.tensor(0, device=device, dtype=self.engine.card_points.dtype)
        )
        trick_pts_sum = card_pts.sum(dim=1, keepdim=True).float()
        trick_pts_ratio = torch.clamp(trick_pts_sum / 30.0, 0.0, 1.0)
        
        c_suits = self.engine.card_suits[safe_cards]
        c_strengths = self.engine.card_strengths[safe_cards]
        trumps = self.engine.trump_suit.unsqueeze(1)
        is_trump = (c_suits == trumps) & valid_cards
        has_trump = is_trump.any(dim=1, keepdim=True)
        lead_suit = c_suits[:, 0:1]
        matches_lead = (c_suits == lead_suit) & valid_cards
        
        eff_str = torch.where(
            has_trump,
            torch.where(is_trump, c_strengths, torch.tensor(-1, device=device)),
            torch.where(matches_lead, c_strengths, torch.tensor(-1, device=device))
        )
        eff_str = torch.where(valid_cards, eff_str, torch.tensor(-10, device=device))
        winner_slot = eff_str.argmax(dim=1)
        winner_abs = self.engine.trick_players.gather(1, winner_slot.unsqueeze(1)).squeeze(1)
        winner_rel = (winner_abs - curr_p) % 4
        
        temp_winner_one_hot = torch.zeros((B, 4), dtype=torch.float32, device=device)
        leading_suit_one_hot = torch.zeros((B, 4), dtype=torch.float32, device=device)
        has_any = (self.engine.trick_len > 0)
        if has_any.any():
            valid_envs = batch_idx[has_any]
            temp_winner_one_hot[valid_envs, winner_rel[has_any].long()] = 1.0
            first_c = safe_cards[has_any, 0]
            first_suit = self.engine.card_suits[first_c].long()
            leading_suit_one_hot[valid_envs, first_suit] = 1.0
            
        context_9 = torch.cat([trick_pts_ratio, temp_winner_one_hot, leading_suit_one_hot], dim=1)
        
        # 2. Semantic card metadata (18 floats: 9 hand + 9 table)
        curr_hand = self.engine.hands[batch_idx, curr_p.long()]
        hand_sem = torch.zeros((B, 9), dtype=torch.float32, device=device)
        for slot in range(3):
            c = curr_hand[:, slot]
            valid = c >= 0
            safe_c = torch.clamp(c, min=0).long()
            is_tr = torch.where(valid, (self.engine.card_suits[safe_c] == self.engine.trump_suit).float(), torch.tensor(0.0, device=device))
            norm_pts = torch.where(valid, self.engine.card_points[safe_c].float() / 11.0, torch.tensor(0.0, device=device))
            norm_str = torch.where(valid, (self.engine.card_strengths[safe_c].float() + 1.0) / 10.0, torch.tensor(0.0, device=device))
            hand_sem[:, slot * 3 + 0] = is_tr
            hand_sem[:, slot * 3 + 1] = norm_pts
            hand_sem[:, slot * 3 + 2] = norm_str
            
        table_sem = torch.zeros((B, 9), dtype=torch.float32, device=device)
        t_len = self.engine.trick_len
        for k in range(3):
            has_k = t_len > k
            if has_k.any():
                c = self.engine.trick_cards[has_k, k]
                safe_c = torch.clamp(c, min=0).long()
                is_tr = (self.engine.card_suits[safe_c] == self.engine.trump_suit[has_k]).float()
                norm_pts = self.engine.card_points[safe_c].float() / 11.0
                norm_str = (self.engine.card_strengths[safe_c].float() + 1.0) / 10.0
                dest_slot = (3 - t_len[has_k] + k).long()
                envs = batch_idx[has_k]
                table_sem[envs, dest_slot * 3 + 0] = is_tr
                table_sem[envs, dest_slot * 3 + 1] = norm_pts
                table_sem[envs, dest_slot * 3 + 2] = norm_str
                
        sem_18 = torch.cat([hand_sem, table_sem], dim=1)
        
        # 3. Endgame Partner Reveal ("Mostrarsi le carte a fine mazzo")
        # When stock is depleted (stock_ptr == 0), teammates see each other's hands (40 + 9 = 49 floats)
        partner_p = (curr_p + 2) % 4
        partner_hand = self.engine.hands[batch_idx, partner_p.long()]
        is_endgame = (self.engine.stock_ptr == 0)
        
        partner_hand_multi_hot = torch.zeros((B, 40), dtype=torch.float32, device=device)
        partner_sem = torch.zeros((B, 9), dtype=torch.float32, device=device)
        
        if is_endgame.any():
            for slot in range(3):
                c = partner_hand[:, slot]
                valid = (c >= 0) & is_endgame
                safe_c = torch.clamp(c, min=0).long()
                
                if valid.any():
                    valid_envs = batch_idx[valid]
                    partner_hand_multi_hot[valid_envs, safe_c[valid]] = 1.0
                
                is_tr = torch.where(valid, (self.engine.card_suits[safe_c] == self.engine.trump_suit).float(), torch.tensor(0.0, device=device))
                norm_pts = torch.where(valid, self.engine.card_points[safe_c].float() / 11.0, torch.tensor(0.0, device=device))
                norm_str = torch.where(valid, (self.engine.card_strengths[safe_c].float() + 1.0) / 10.0, torch.tensor(0.0, device=device))
                partner_sem[:, slot * 3 + 0] = is_tr
                partner_sem[:, slot * 3 + 1] = norm_pts
                partner_sem[:, slot * 3 + 2] = norm_str
                
        partner_info_49 = torch.cat([partner_hand_multi_hot, partner_sem], dim=1)
        
        actor_obs_v2 = torch.cat([actor_base, context_9, sem_18, partner_info_49], dim=1)
        critic_state_v2 = torch.cat([critic_base, context_9, sem_18, partner_info_49], dim=1)
        
        return actor_obs_v2, critic_state_v2, action_mask


