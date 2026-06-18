#!/usr/bin/env python3
"""
產生 README 用圖（Fig 1–2）：
  Fig 1 — Kundur KA 弱阻尼掃描（ANDES min ζ vs 物理損失）
  Fig 2 — s 平面極點圖（KA=10 vs KA=200 小訊號特徵值）

執行：
  pip install andes matplotlib
  python examples/generate_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from jacobi_csd_nn import damping_ratios_from_eigenvalues, stable_jacobian_eigvals

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
KA_SWEEP = [10, 20, 50, 200]
MIN_DAMPING = 0.05

# ANDES 不可用時的備援數據（來自 test_jacobi_andes.py 實測）
FALLBACK = {
    10: {"min_z": 0.0372, "loss": 5.44e-5},
    20: {"min_z": 0.0343, "loss": 5.75e-5},
    50: {"min_z": 0.0220, "loss": 7.82e-5},
    200: {"min_z": 0.0024, "loss": 1.35e-4},
}


def _andes_case_path() -> str:
    import andes

    return andes.get_case("kundur/kundur_full.xlsx")


def collect_ka_sweep():
    """回傳 (ka_list, min_z_list, loss_list, eig_by_ka)。"""
    try:
        import andes  # noqa: F401
    except ImportError:
        kas = list(FALLBACK.keys())
        return (
            kas,
            [FALLBACK[k]["min_z"] for k in kas],
            [FALLBACK[k]["loss"] for k in kas],
            {},
        )

    import andes

    torch.set_default_dtype(torch.float64)
    min_z_list, loss_list, eig_by_ka = [], [], {}

    for ka in KA_SWEEP:
        ss = andes.load(_andes_case_path(), setup=False, no_output=True)
        n = len(ss.EXDC2.KA.v)
        ss.EXDC2.KA.v = [float(ka)] * n
        ss.setup()
        ss.PFlow.run()
        ss.EIG.run()

        zetas = []
        for mu in ss.EIG.mu:
            if abs(mu.imag) < 1e-10:
                continue
            zetas.append(-mu.real / abs(mu))
        min_z = float(min(zetas))

        ev = torch.tensor(ss.EIG.mu, dtype=torch.complex128)
        z_all = damping_ratios_from_eigenvalues(ev)
        loss = float(torch.mean(torch.relu(MIN_DAMPING - z_all) ** 2).item())

        min_z_list.append(min_z)
        loss_list.append(loss)
        eig_by_ka[ka] = np.array(ss.EIG.mu)

    return KA_SWEEP, min_z_list, loss_list, eig_by_ka


def fig1_ka_sweep(kas, min_z, loss_phys, out: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    color_z = "#2563eb"
    color_l = "#dc2626"

    ax1.plot(kas, min_z, "o-", color=color_z, lw=2, ms=8, label=r"ANDES min $\zeta$")
    ax1.axhline(MIN_DAMPING, color="#64748b", ls="--", lw=1.2, label=f"Threshold ({MIN_DAMPING:.0%})")
    ax1.set_xlabel("Exciter gain KA")
    ax1.set_ylabel(r"Minimum damping ratio $\zeta$")
    ax1.set_xticks(kas)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(kas, np.array(loss_phys) * 1e4, "s--", color=color_l, lw=2, ms=7, label=r"Physics loss ($\times 10^4$)")
    ax2.set_ylabel(r"Physics loss (ReLU violation$^2$, $\times 10^4$)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=9)

    ax1.set_title("Kundur 4-machine: weak damping vs KA (ANDES small-signal)")
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig2_splane(eig_by_ka: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    if 10 in eig_by_ka and 200 in eig_by_ka:
        for ka, color, label in [(10, "#16a34a", "KA=10 (stronger damping)"), (200, "#dc2626", "KA=200 (weaker damping)")]:
            mu = eig_by_ka[ka]
            re = np.real(mu)
            im = np.imag(mu)
            mask = np.abs(im) > 1e-8
            ax.scatter(re[mask], im[mask], s=28, alpha=0.75, c=color, edgecolors="white", linewidths=0.4, label=label)
    else:
        # 無 ANDES：示意 Jordan block 重根 vs 保護後分裂
        ax.scatter([-0.1, -0.1], [0, 0], s=120, c="#dc2626", marker="x", lw=2.5, label="Jordan block (repeated λ)")
        prot = stable_jacobian_eigvals(
            torch.tensor([[[-0.1, 1.0], [0.0, -0.1]]], dtype=torch.float64)
        )[0].detach().numpy()
        ax.scatter(prot.real, prot.imag, s=60, c="#2563eb", label="After repeated-root protection")

    ax.axvline(0, color="black", lw=0.8)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvspan(0, ax.get_xlim()[1] if ax.get_xlim()[1] > 0 else 0.5, alpha=0.06, color="red")
    ax.set_xlabel(r"Real($\lambda$)")
    ax.set_ylabel(r"Imag($\lambda$)")
    ax.set_title("S-plane eigenvalues (small-signal modes)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    kas, min_z, loss_phys, eig_by_ka = collect_ka_sweep()

    p1 = OUT / "fig1_ka_sweep.png"
    p2 = OUT / "fig2_splane.png"
    fig1_ka_sweep(kas, min_z, loss_phys, p1)
    fig2_splane(eig_by_ka, p2)

    print(f"Saved: {p1}")
    print(f"Saved: {p2}")


if __name__ == "__main__":
    main()
