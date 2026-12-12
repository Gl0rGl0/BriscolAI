"""models.py - PyTorch Actor-Critic neural network models for 4-Player Briscola.

Features:
- Parameter sharing across all 4 seats.
- Action masking with -1e8 on illegal action logits.
- LayerNorm and GELU activations.
- Orthogonal initialization for stable MAPPO training.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
from torch.distributions import Categorical

from environment import ACTOR_OBS_DIM, CRITIC_STATE_DIM, ACTION_DIM


def layer_init(layer: nn.Linear, std: float = 1.414, bias_const: float = 0.0) -> nn.Linear:
    """Orthogonal layer initialization with specific standard deviation."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class Actor(nn.Module):
    """Decentralized Actor network mapping egocentric observations to 3 action logits."""

    def __init__(self, obs_dim: int = ACTOR_OBS_DIM, action_dim: int = ACTION_DIM, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim // 2)),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            layer_init(nn.Linear(hidden_dim // 2, action_dim), std=0.01),
        )

    def forward(self, obs: torch.Tensor, action_mask: torch.Tensor) -> Categorical:
        """Forward pass applying action mask and returning Categorical distribution.
        
        Args:
            obs: (B, 367) float tensor
            action_mask: (B, 3) bool tensor (True for legal actions)
            
        Returns:
            dist: Categorical distribution over legal actions
        """
        logits = self.net(obs)
        # ponytail: direct torch.where mask replaces custom probability re-normalizers
        masked_logits = torch.where(action_mask, logits, torch.tensor(-1e8, device=logits.device, dtype=logits.dtype))
        return Categorical(logits=masked_logits)

    def get_action(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample action and compute its log probability."""
        dist = self(obs, action_mask)
        if deterministic:
            # Masked argmax
            masked_logits = dist.logits
            action = torch.argmax(masked_logits, dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob

    def evaluate_action(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor,
        action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute log probability and entropy for given actions."""
        dist = self(obs, action_mask)
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return log_prob, entropy


class Critic(nn.Module):
    """Centralized Critic network mapping global state to scalar value baseline V(s)."""

    def __init__(self, state_dim: int = CRITIC_STATE_DIM, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(state_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim // 2)),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            layer_init(nn.Linear(hidden_dim // 2, 1), std=1.0),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Compute scalar state value V(s). Returns (B,) float tensor."""
        return self.net(state).squeeze(-1)


ACTOR_OBS_DIM_V2 = 443
CRITIC_STATE_DIM_V2 = 603


class ActorV2(nn.Module):
    """V2 Decentralized Actor network with rich Feature Engineering (443-dim).
    
    Includes:
    - 367 base egocentric observation
    - 9 immediate trick context features (trick points, temp winner, lead suit)
    - 18 semantic card metadata (is_trump, norm_points, norm_rank for hand & trick cards)
    - 49 endgame partner reveal features (partner hand multi-hot + partner semantics when stock is empty)
    """

    def __init__(self, obs_dim: int = ACTOR_OBS_DIM_V2, action_dim: int = ACTION_DIM, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim // 2)),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            layer_init(nn.Linear(hidden_dim // 2, action_dim), std=0.01),
        )

    def forward(self, obs: torch.Tensor, action_mask: torch.Tensor) -> Categorical:
        logits = self.net(obs)
        masked_logits = torch.where(action_mask, logits, torch.tensor(-1e8, device=logits.device, dtype=logits.dtype))
        return Categorical(logits=masked_logits)

    def get_action(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dist = self(obs, action_mask)
        if deterministic:
            action = torch.argmax(dist.logits, dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob

    def evaluate_action(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor,
        action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dist = self(obs, action_mask)
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return log_prob, entropy


class CriticV2(nn.Module):
    """V2 Centralized Critic with Bounded Tanh scaling matching terminal return [-1.5, +1.5]."""

    def __init__(self, state_dim: int = CRITIC_STATE_DIM_V2, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(state_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim // 2)),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            layer_init(nn.Linear(hidden_dim // 2, 1), std=1.0),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        raw_val = self.net(state).squeeze(-1)
        # Bounded scaling: ensures GAE value baseline strictly respects terminal payoff limits
        return 1.5 * torch.tanh(raw_val)

