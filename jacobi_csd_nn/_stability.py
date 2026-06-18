"""非對稱 Jacobian 重根 / Jordan block 可微保護與阻尼比計算。"""

from __future__ import annotations

import torch


def _jordan_break_matrix(n: int, device, dtype) -> torch.Tensor:
    """
    固定上超對角基準矩陣，用於打破 Jordan block 鏈式重根。
    對 J + eps * P 做特徵值分解時，重根分裂為簡單根，eig 反向傳播可保持有限。
    """
    p = torch.zeros(n, n, device=device, dtype=dtype)
    if n > 1:
        p = p + torch.diag(torch.ones(n - 1, device=device, dtype=dtype), diagonal=1)
    return p / (p.norm() + 1e-15)


def stable_jacobian_eigvals(
    jacobian_batch: torch.Tensor,
    *,
    eps_diag: float = 1e-7,
    eps_chain: float = 1e-8,
    eps_skew: float = 1e-9,
) -> torch.Tensor:
    """
    非對稱 Jacobian 的重根 / Jordan block 保護特徵值。

    電力系統在極端邊界下，離散雅可比可能出現代数重根 > 几何重根；
    此時 torch.linalg.eigvals 的 VJP 含 1/(λ_i - λ_j) 奇異項，梯度易為 NaN。
    以可微、确定性的微擾將重根分裂為簡單根，物理量誤差為 O(eps)。
    """
    *batch_dims, n, _ = jacobian_batch.shape
    device, dtype = jacobian_batch.device, jacobian_batch.dtype

    eye = torch.eye(n, device=device, dtype=dtype).expand(*batch_dims, n, n)
    chain = _jordan_break_matrix(n, device, dtype).expand(*batch_dims, n, n)

    j_reg = jacobian_batch + eps_diag * eye + eps_chain * chain

    if eps_skew > 0:
        skew = j_reg - j_reg.transpose(-1, -2)
        skew_norm = skew.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        j_reg = j_reg + eps_skew * (skew / skew_norm)

    return torch.linalg.eigvals(j_reg)


def damping_ratios_from_eigenvalues(
    eigenvalues: torch.Tensor,
    *,
    eps_magnitude: float = 1e-8,
) -> torch.Tensor:
    """由特徵值計算阻尼比 ζ = -σ / |λ|，並對 |λ|→0 做幅值下限保護。"""
    sigma = eigenvalues.real
    omega = eigenvalues.imag
    eps2 = float(eps_magnitude) ** 2
    magnitude = torch.sqrt(sigma.square() + omega.square() + eps2)
    zeta = -sigma / magnitude
    return torch.nan_to_num(zeta, nan=0.0, posinf=0.0, neginf=0.0)
