# Jacobi CSD-NN

**Differentiable Jacobian damping-ratio physics loss** — a reference implementation of CSD Engine A for power-grid trajectory neural networks.

This package wraps the Jacobian eigenvalue proxy from [CSD-Grid-Dual-Engine](https://github.com/chihsingwu/CSD-Grid-Dual-Engine) as a **trainable PyTorch physics loss**, validated against the [ANDES](https://github.com/CURENT/andes) Kundur four-machine benchmark.

> TaiScience Research Group | Educational / research reference — not a commercial grid product.

**Languages:** [繁體中文](README.md) · **English**

---

## Overview

| Module | Description |
|--------|-------------|
| `TrajectoryPredictor` | MLP: `x_t → x_{t+1}` (default 6-D state) |
| `EngineAPhysicsLoss` | MSE + damping violation penalty `ReLU(ζ_min − ζ)²` |
| `stable_jacobian_eigvals` | Differentiable **repeated-root / Jordan block** protection for non-symmetric Jacobians |
| `damping_ratios_from_eigenvalues` | ζ = −σ / \|λ\| with magnitude floor |

### Physics

For a discrete map `x_{t+1} = f(x_t)` with Jacobian `J = ∂f/∂x` and eigenvalues `λ = σ ± jω`:

\[
\zeta = -\frac{\sigma}{\sqrt{\sigma^2 + \omega^2}}
\]

When `ζ < ζ_min` (default 5%), a physics penalty is applied to steer the network away from weakly damped or unstable regimes.

### Validation figures

**Fig 1 — Kundur KA weak-damping sweep (ANDES small-signal)**

![KA sweep: minimum damping ratio and physics loss vs exciter gain KA](docs/figures/fig1_ka_sweep.png)

**Fig 2 — S-plane oscillatory modes (KA=10 vs KA=200)**

![S-plane eigenvalues for Kundur system at KA=10 and KA=200](docs/figures/fig2_splane.png)

Regenerate figures:

```bash
pip install andes matplotlib
python examples/generate_figures.py
```

### Repeated-root protection

Near critical boundaries, Jacobians may develop Jordan blocks. The VJP of `torch.linalg.eigvals` then contains singular terms `1/(λ_i − λ_j)` and gradients can become **NaN**. This package splits repeated roots with three deterministic, differentiable perturbations:

```
J_reg = J + ε_diag·I + ε_chain·P + ε_skew·skew(J)/‖skew(J)‖
```

| Parameter | Default | Role |
|-----------|---------|------|
| `eig_jitter_diag` | 1e-7 | Diagonal jitter |
| `eig_jitter_chain` | 1e-8 | Upper shift matrix; breaks Jordan chains |
| `eig_jitter_skew` | 1e-9 | Skew-symmetric jitter |
| `eig_magnitude_eps` | 1e-8 | \|λ\| floor for damping ratio |

---

## Repository layout

```
Jacobi_CSD_NN/
├── README.md               # Traditional Chinese
├── README_EN.md            # This file
├── requirements.txt
├── pyproject.toml
├── jacobi_csd_nn/          # Main package
│   ├── __init__.py
│   ├── _stability.py       # Repeated-root protection + damping ratio
│   ├── model.py            # TrajectoryPredictor
│   └── loss.py             # EngineAPhysicsLoss
├── docs/
│   └── figures/            # README figures (fig1, fig2)
├── examples/
│   ├── smoke_test.py       # Synthetic smoke test
│   └── generate_figures.py # Generate README figures
├── tests/
│   └── test_jacobi_andes.py  # ANDES Kundur validation (5 tests)
└── jacobi_CSD.py           # Backward-compatible entry point
```

---

## Installation

```bash
cd Jacobi_CSD_NN
pip install -e .

# Include ANDES validation tests
pip install -e ".[dev]"
```

**Recommendation:** use FP64 for stable eigenvalue analysis.

```python
import torch
torch.set_default_dtype(torch.float64)
```

---

## Quick start

```python
import torch
from jacobi_csd_nn import TrajectoryPredictor, EngineAPhysicsLoss

torch.set_default_dtype(torch.float64)

model = TrajectoryPredictor(state_dim=6)
loss_fn = EngineAPhysicsLoss(model=model, min_damping=0.05)

x = torch.randn(32, 6)   # current state
y = torch.randn(32, 6)   # next-step ground truth

loss_mse, loss_phys = loss_fn(x, y)
total = loss_mse + 10.0 * loss_phys
total.backward()
```

---

## Running tests

### 1. Smoke test (torch only, no ANDES)

```bash
python examples/smoke_test.py
```

### 2. Full ANDES Kundur validation

```bash
pip install andes
python tests/test_jacobi_andes.py
```

On Windows, set UTF-8 if console encoding issues appear:

```powershell
$env:PYTHONUTF8=1
python tests/test_jacobi_andes.py
```

| Test | Description |
|------|-------------|
| TEST 1 | Damping ratio vs ANDES EIG |
| TEST 2 | OLS Jacobian vs PyTorch `jacfwd` |
| TEST 3 | Physics loss forward / backward pass |
| TEST 4 | KA weak-damping Spearman correlation |
| TEST 5 | Jordan block repeated-root NaN protection |

---

## ANDES integration

ANDES time-domain trajectories should be PCA-reduced to 6 dimensions (consistent with CSD-EWS):

```python
# y: ANDES TDS output (T, 144); use first 20 channels (angles + voltages)
# standardize → SVD → 6-D → (x_t, x_{t+1}) pairs
# see pca_to_state_dim() in tests/test_jacobi_andes.py
```

---

## Related projects

- [CSD-Grid-Dual-Engine](https://github.com/chihsingwu/CSD-Grid-Dual-Engine) — dual-engine CSD reference package
- [ANDES](https://github.com/CURENT/andes) — power system dynamic simulation
- [TaiScience](https://taiscience.org) — CSD-EWS pole / damping-ratio demos

---

## License

MIT License — for research and education only. Simulation results do not constitute grid operation advice.
