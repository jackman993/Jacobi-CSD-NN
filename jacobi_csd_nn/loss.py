"""Engine A：雅可比特徵值物理損失。"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.func import functional_call, jacfwd, vmap

from ._stability import damping_ratios_from_eigenvalues, stable_jacobian_eigvals


class EngineAPhysicsLoss(nn.Module):
    """
    複合損失 = MSE(軌跡) + 阻尼比違規懲罰。

    對每個 batch 樣本計算模型 Jacobian J = ∂f/∂x，
    由 J 的特徵值推得阻尼比 ζ，懲罰 ζ < min_damping 的模態。
    """

    def __init__(
        self,
        model,
        state_dim: int = 6,
        min_damping: float = 0.05,
        eig_jitter_diag: float = 1e-7,
        eig_jitter_chain: float = 1e-8,
        eig_jitter_skew: float = 1e-9,
        eig_magnitude_eps: float = 1e-8,
    ):
        super().__init__()
        self.model = model
        self.state_dim = state_dim
        self.min_damping = min_damping
        self.eig_jitter_diag = eig_jitter_diag
        self.eig_jitter_chain = eig_jitter_chain
        self.eig_jitter_skew = eig_jitter_skew
        self.eig_magnitude_eps = eig_magnitude_eps

    def forward(self, x_batch, y_true_batch):
        """
        Args:
            x_batch:      (B, state_dim) 當前狀態
            y_true_batch: (B, state_dim) 下一時間步真值

        Returns:
            loss_mse, loss_physics
        """
        y_pred_batch = self.model(x_batch)
        loss_mse = (y_pred_batch - y_true_batch).square().mean()

        params = dict(self.model.named_parameters())
        buffers = dict(self.model.named_buffers())

        def stateless_forward(x_single):
            return functional_call(self.model, (params, buffers), x_single)

        jacobian_batch = vmap(jacfwd(stateless_forward))(x_batch)

        eigenvalues = stable_jacobian_eigvals(
            jacobian_batch,
            eps_diag=self.eig_jitter_diag,
            eps_chain=self.eig_jitter_chain,
            eps_skew=self.eig_jitter_skew,
        )

        damping_ratios = damping_ratios_from_eigenvalues(
            eigenvalues,
            eps_magnitude=self.eig_magnitude_eps,
        )

        violation = (self.min_damping - damping_ratios).relu()
        violation = torch.nan_to_num(violation, nan=0.0, posinf=0.0, neginf=0.0)
        loss_physics = violation.square().mean()

        return loss_mse, loss_physics
