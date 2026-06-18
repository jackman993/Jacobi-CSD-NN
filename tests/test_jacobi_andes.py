#!/usr/bin/env python3
"""
ANDES Kundur 四機組數據驗證（可選依賴 andes）
============================================
  TEST 1  阻尼比公式 vs ANDES EIG
  TEST 2  OLS 雅可比 vs PyTorch jacfwd
  TEST 3  EngineAPhysicsLoss 正向 + 反向
  TEST 4  KA 弱阻尼掃描 Spearman
  TEST 5  Jordan block 重根梯度保護
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from numpy.linalg import eigvals, lstsq, matrix_rank
from scipy.stats import spearmanr

from jacobi_csd_nn import (
    EngineAPhysicsLoss,
    TrajectoryPredictor,
    damping_ratios_from_eigenvalues,
    stable_jacobian_eigvals,
)

warnings.filterwarnings("ignore", category=UserWarning)

torch.set_default_dtype(torch.float64)

STATE_DIM = 6
MIN_DAMPING = 0.05
KUNDUR_IDX = list(range(0, 20))
KA_SWEEP = [10, 20, 50, 200]


def _andes_case_path() -> str:
    import andes

    return andes.get_case("kundur/kundur_full.xlsx")


def simulate_kundur(
    ka: float = 20.0,
    bus: int = 7,
    tc: float = 1.1,
    tf: float = 8.0,
    tstep: float = 1 / 60,
):
    import andes

    ss = andes.load(_andes_case_path(), setup=False, no_output=True)
    n = len(ss.EXDC2.KA.v)
    ss.EXDC2.KA.v = [float(ka)] * n
    ss.add("Fault", {"idx": "F1", "bus": bus, "tf": 1.0, "tc": tc, "xf": 0.01})
    ss.setup()
    ss.PFlow.run()
    ss.TDS.config.tf = tf
    ss.TDS.config.tstep = tstep
    ss.TDS.run()
    return ss, np.asarray(ss.dae.ts.t), np.asarray(ss.dae.ts.y)


def andes_eig_damping_ratios(ss) -> np.ndarray:
    if not getattr(ss.PFlow, "converged", False):
        ss.PFlow.run()
    ss.EIG.run()
    zetas = []
    for mu in ss.EIG.mu:
        if abs(mu.imag) < 1e-10:
            continue
        zetas.append(-mu.real / abs(mu))
    return np.array(zetas, dtype=np.float64)


def pca_to_state_dim(y: np.ndarray, idx: list[int], state_dim: int = STATE_DIM):
    sub = y[:, idx].astype(np.float64)
    mu = sub.mean(axis=0)
    sig = sub.std(axis=0) + 1e-10
    sub = (sub - mu) / sig
    _, s, vt = np.linalg.svd(sub, full_matrices=False)
    return sub @ vt[:state_dim].T * s[:state_dim]


def build_transition_pairs(y_pca: np.ndarray):
    x = y_pca[:-1]
    y = y_pca[1:]
    return torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)


def ols_jacobian(x_batch: torch.Tensor, y_batch: torch.Tensor) -> np.ndarray:
    x = x_batch.detach().numpy()
    y = y_batch.detach().numpy()
    if matrix_rank(x) < x.shape[1]:
        raise ValueError("OLS 秩不足")
    j, _, _, _ = lstsq(x, y, rcond=None)
    return j


class LinearTrajectoryPredictor(torch.nn.Module):
    def __init__(self, weight: np.ndarray):
        super().__init__()
        d_out, d_in = weight.shape
        lin = torch.nn.Linear(d_in, d_out, bias=False, dtype=torch.float64)
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(weight.T, dtype=torch.float64))
        self.net = torch.nn.Sequential(lin)

    def forward(self, x):
        return self.net(x)


def test_damping_formula_vs_andes(ka: float = 20.0) -> None:
    print("\n[TEST 1] 阻尼比公式 vs ANDES EIG")
    ss, _, _ = simulate_kundur(ka=ka, tf=2.0)
    ref_min = float(np.min(andes_eig_damping_ratios(ss)))
    ss.EIG.run()
    torch_z = []
    for mu in ss.EIG.mu:
        if abs(mu.imag) < 1e-10:
            continue
        ev = torch.tensor(complex(mu.real, mu.imag), dtype=torch.complex128)
        torch_z.append(float(damping_ratios_from_eigenvalues(ev).item()))
    torch_min = min(torch_z)
    err = abs(ref_min - torch_min)
    print(f"  ANDES min z = {ref_min:.6f}, Torch = {torch_min:.6f}, |d| = {err:.2e}")
    assert err < 1e-10
    print("  [PASS]")


def test_ols_vs_torch_jacfwd(ka: float = 20.0) -> None:
    print("\n[TEST 2] OLS 雅可比 vs PyTorch jacfwd")
    from torch.func import functional_call, jacfwd, vmap

    _, t, y = simulate_kundur(ka=ka, tf=5.0)
    y_pca = pca_to_state_dim(y[t >= 1.0], KUNDUR_IDX, STATE_DIM)
    x_batch, y_batch = build_transition_pairs(y_pca)
    j_ols = ols_jacobian(x_batch, y_batch)
    model = LinearTrajectoryPredictor(j_ols)

    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())

    def fwd(x):
        return functional_call(model, (params, buffers), x)

    j_torch = vmap(jacfwd(fwd))(x_batch[:32])[0].detach().numpy()
    err = np.max(np.abs(np.sort(eigvals(j_ols)) - np.sort(eigvals(j_torch))))
    print(f"  max |lambda_OLS - lambda_jacfwd| = {err:.2e}")
    assert err < 1e-5
    print("  [PASS]")


def test_engine_a_physics_loss(ka: float = 20.0) -> None:
    print("\n[TEST 3] EngineAPhysicsLoss 正向 + 反向")
    _, t, y = simulate_kundur(ka=ka, tf=4.0)
    y_pca = pca_to_state_dim(y[t >= 1.0], KUNDUR_IDX, STATE_DIM)
    x_batch, y_batch = build_transition_pairs(y_pca)

    predictor = TrajectoryPredictor(state_dim=STATE_DIM)
    loss_fn = EngineAPhysicsLoss(model=predictor, state_dim=STATE_DIM, min_damping=MIN_DAMPING)
    xb, yb = x_batch[:32], y_batch[:32]
    loss_mse, loss_phys = loss_fn(xb, yb)
    total = loss_mse + 10.0 * loss_phys
    total.backward()
    print(f"  Loss_MSE={loss_mse.item():.4f} Loss_Phys={loss_phys.item():.4f} Grad OK={predictor.net[0].weight.grad is not None}")
    assert predictor.net[0].weight.grad is not None and torch.isfinite(total).all()
    print("  [PASS]")


def test_ka_sweep_monotonicity() -> None:
    print("\n[TEST 4] KA 掃描 Spearman")
    ka_list, min_zetas, phys_losses = [], [], []
    for ka in KA_SWEEP:
        ss, _, _ = simulate_kundur(ka=ka, tf=1.0)
        z_min = float(np.min(andes_eig_damping_ratios(ss)))
        ss.EIG.run()
        ev = torch.tensor(ss.EIG.mu, dtype=torch.complex128)
        z_all = damping_ratios_from_eigenvalues(ev)
        loss_phys = float(torch.mean(torch.relu(MIN_DAMPING - z_all) ** 2).item())
        ka_list.append(ka)
        min_zetas.append(z_min)
        phys_losses.append(loss_phys)
        print(f"  KA={ka:4d} min_z={z_min:.4f} Loss_Phys={loss_phys:.6f}")
    rho_z, _ = spearmanr(ka_list, min_zetas)
    rho_p, _ = spearmanr(ka_list, phys_losses)
    print(f"  Spearman(KA,z)={rho_z:+.3f} Spearman(KA,Loss)={rho_p:+.3f}")
    assert rho_z < -0.9 and rho_p > 0.9
    print("  [PASS]")


def test_jordan_block_repeated_root_protection() -> None:
    print("\n[TEST 5] Jordan block 重根保護")
    jordan = torch.zeros(STATE_DIM, STATE_DIM)
    jordan[0, 0] = jordan[1, 1] = -0.1
    jordan[0, 1] = 1.0

    j_raw = jordan.unsqueeze(0).clone().requires_grad_(True)
    eigs_raw = torch.linalg.eigvals(j_raw)
    s, o = eigs_raw.real, eigs_raw.imag
    z_raw = -s / (torch.sqrt(s**2 + o**2) + 1e-8)
    z_raw.min().backward()
    raw_nan = bool(torch.isnan(j_raw.grad).any())

    j_safe = jordan.unsqueeze(0).clone().requires_grad_(True)
    z_safe = damping_ratios_from_eigenvalues(stable_jacobian_eigvals(j_safe))
    (z_safe**2).sum().backward()
    safe_finite = bool(torch.isfinite(j_safe.grad).all())

    jordan_u = torch.zeros(STATE_DIM, STATE_DIM)
    jordan_u[0, 0] = jordan_u[1, 1] = 0.04
    jordan_u[0, 1] = 1.0
    model = LinearTrajectoryPredictor(jordan_u.numpy())
    x = torch.randn(8, STATE_DIM, dtype=torch.float64)
    y = x @ torch.tensor(jordan_u.numpy().T, dtype=torch.float64)
    loss_fn = EngineAPhysicsLoss(model=model, state_dim=STATE_DIM, min_damping=MIN_DAMPING)
    for p in model.parameters():
        p.requires_grad_(True)
    _, loss_phys = loss_fn(x, y)
    loss_phys.backward()
    engine_finite = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    print(f"  raw NaN={raw_nan} safe finite={safe_finite} engine finite={engine_finite}")
    assert raw_nan and safe_finite and engine_finite
    print("  [PASS]")


def run_all() -> None:
    print("=" * 60)
    print("Jacobi CSD-NN — ANDES Kundur 驗證")
    print("=" * 60)
    test_damping_formula_vs_andes()
    test_ols_vs_torch_jacfwd()
    test_engine_a_physics_loss()
    test_ka_sweep_monotonicity()
    test_jordan_block_repeated_root_protection()
    print("\n" + "=" * 60)
    print("全部 ANDES 數據測試通過")
    print("=" * 60)


if __name__ == "__main__":
    try:
        run_all()
    except Exception as exc:
        print(f"\n[FAIL] {exc}")
        sys.exit(1)
