#!/usr/bin/env python3
"""本地煙霧測試：合成數據 + Jordan block 重根保護。"""

from __future__ import annotations

import torch

from jacobi_csd_nn import (
    EngineAPhysicsLoss,
    TrajectoryPredictor,
    damping_ratios_from_eigenvalues,
    stable_jacobian_eigvals,
)

torch.set_default_dtype(torch.float64)


def main() -> None:
    batch = 32
    state_dim = 6

    predictor = TrajectoryPredictor(state_dim=state_dim)
    loss_fn = EngineAPhysicsLoss(model=predictor, state_dim=state_dim, min_damping=0.05)

    torch.manual_seed(42)
    x = torch.randn(batch, state_dim)
    y_true = x * 0.9 + torch.randn(batch, state_dim) * 0.1

    loss_mse, loss_phys = loss_fn(x, y_true)
    total = loss_mse + 10.0 * loss_phys
    total.backward()

    print("--- Engine A 物理損失計算成功 ---")
    print(f"Loss_MSE   = {loss_mse.item():.6f}")
    print(f"Loss_Phys  = {loss_phys.item():.6f}")
    print(f"Total      = {total.item():.6f}")
    print(f"Grad OK    = {predictor.net[0].weight.grad is not None}")

    print("\n--- Jordan Block 重根保護測試 ---")
    jordan = torch.zeros(state_dim, state_dim)
    jordan[0, 0] = jordan[1, 1] = -0.1
    jordan[0, 1] = 1.0
    jordan = jordan.unsqueeze(0).requires_grad_(True)

    eigs = stable_jacobian_eigvals(jordan)
    zeta = damping_ratios_from_eigenvalues(eigs)
    (zeta**2).sum().backward()

    grad_finite = bool(torch.isfinite(jordan.grad).all())
    print(f"Jordan grad finite = {grad_finite}")
    if not grad_finite:
        raise RuntimeError("Jordan block 梯度仍含 NaN")


if __name__ == "__main__":
    main()
