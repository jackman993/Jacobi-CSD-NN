"""軌跡預測 MLP。"""

from __future__ import annotations

import torch.nn as nn


class TrajectoryPredictor(nn.Module):
    """簡易 MLP：x_t -> x_{t+1}，預設 6 維狀態。"""

    def __init__(self, state_dim: int = 6, hidden_dim: int = 32):
        super().__init__()
        self.state_dim = state_dim
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, state_dim),
        )

    def forward(self, x):
        return self.net(x)
