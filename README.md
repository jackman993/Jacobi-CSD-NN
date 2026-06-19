# Jacobi CSD-NN

**可微 Jacobian 阻尼比物理損失** — 電力系統軌跡神經網路的 CSD Engine A 參考實作。

本套件將 [CSD-Grid-Dual-Engine](https://github.com/chihsingwu/CSD-Grid-Dual-Engine) 的 Jacobian 特徵值代理，封裝為 **PyTorch 可訓練物理損失**，並以 [ANDES](https://github.com/CURENT/andes) Kundur 四機組基準驗證數值一致性。

> TaiScience Research Group | 教學 / 研究參考實作，非商用電網產品。

**語言：** **繁體中文** · [English](README_EN.md)

---

## 功能摘要

| 模組 | 說明 |
|------|------|
| `TrajectoryPredictor` | MLP：`x_t → x_{t+1}`（預設 6 維） |
| `EngineAPhysicsLoss` | MSE + 阻尼比違規懲罰 `ReLU(ζ_min − ζ)²` |
| `stable_jacobian_eigvals` | 非對稱 Jacobian **重根 / Jordan block** 可微保護 |
| `damping_ratios_from_eigenvalues` | ζ = −σ / \|λ\|，含幅值下限 |

### 物理公式

離散映射 `x_{t+1} = f(x_t)` 的 Jacobian `J = ∂f/∂x` 特徵值 `λ = σ ± jω`：

\[
\zeta = -\frac{\sigma}{\sqrt{\sigma^2 + \omega^2}}
\]

當 `ζ < ζ_min`（預設 5%）時施加物理懲罰，引導 NN 遠離弱阻尼 / 不穩定邊界。

### 驗證圖表

**Fig 1 — Kundur KA 弱阻尼掃描（ANDES 小訊號）**

![KA sweep: minimum damping ratio and physics loss vs exciter gain KA](docs/figures/fig1_ka_sweep.png)

**Fig 2 — s 平面振盪模態極點（KA=10 vs KA=200）**

![S-plane eigenvalues for Kundur system at KA=10 and KA=200](docs/figures/fig2_splane.png)

重新產生圖表：

```powershell
pip install andes matplotlib
python examples/generate_figures.py
```

### 重根保護

極端邊界下 Jacobian 可能出現 Jordan block，導致 `eigvals` 反向傳播 NaN。本套件以三層確定性微擾分裂重根：

```
J_reg = J + ε_diag·I + ε_chain·P + ε_skew·skew(J)/‖skew(J)‖
```

| 參數 | 預設 | 作用 |
|------|------|------|
| `eig_jitter_diag` | 1e-7 | 對角微擾 |
| `eig_jitter_chain` | 1e-8 | 上超對角，打破 Jordan 链 |
| `eig_jitter_skew` | 1e-9 | 反對稱微擾 |
| `eig_magnitude_eps` | 1e-8 | \|λ\| 下限 |

---

## 目錄結構

```
Jacobi_CSD_NN/
├── README.md
├── README_EN.md
├── requirements.txt
├── pyproject.toml
├── jacobi_csd_nn/          # 主套件
│   ├── __init__.py
│   ├── _stability.py       # 重根保護 + 阻尼比
│   ├── model.py            # TrajectoryPredictor
│   └── loss.py             # EngineAPhysicsLoss
├── docs/
│   └── figures/            # README 圖表（fig1, fig2）
├── examples/
│   ├── smoke_test.py       # 合成數據煙霧測試
│   └── generate_figures.py # 產生 README 圖表
├── tests/
│   └── test_jacobi_andes.py  # ANDES Kundur 驗證（5 項）
└── jacobi_CSD.py           # 向後相容入口
```

---

## 安裝

```powershell
cd C:\Users\User\Downloads\Jacobi_CSD_NN
pip install -e .

# 含 ANDES 驗證測試
pip install -e ".[dev]"
```

**建議**：使用 FP64 以確保特徵值穩定。

```python
import torch
torch.set_default_dtype(torch.float64)
```

---

## 快速開始

```python
import torch
from jacobi_csd_nn import TrajectoryPredictor, EngineAPhysicsLoss

torch.set_default_dtype(torch.float64)

model = TrajectoryPredictor(state_dim=6)
loss_fn = EngineAPhysicsLoss(model=model, min_damping=0.05)

x = torch.randn(32, 6)          # 當前狀態
y = torch.randn(32, 6)          # 下一時間步真值

loss_mse, loss_phys = loss_fn(x, y)
total = loss_mse + 10.0 * loss_phys
total.backward()
```

---

## 執行測試

### 1. 煙霧測試（僅 torch，無 ANDES）

```powershell
python examples/smoke_test.py
```

### 2. ANDES Kundur 完整驗證

```powershell
pip install andes
$env:PYTHONUTF8=1
python tests/test_jacobi_andes.py
```

| 測試 | 內容 |
|------|------|
| TEST 1 | 阻尼比 vs ANDES EIG |
| TEST 2 | OLS 雅可比 vs jacfwd |
| TEST 3 | 物理損失正向 / 反向 |
| TEST 4 | KA 弱阻尼 Spearman |
| TEST 5 | Jordan block 重根 NaN 保護 |

---

## 與 ANDES 整合

ANDES 時域軌跡需 PCA 降維至 6 維（與 CSD-EWS 一致）：

```python
# y: ANDES TDS 輸出 (T, 144)，取前 20 通道（相角 + 電壓）
# 標準化 → SVD → 6 維 → (x_t, x_{t+1}) 配對
# 詳見 tests/test_jacobi_andes.py 的 pca_to_state_dim()
```

---

## 相關專案

- [CSD-Grid-Dual-Engine](https://github.com/chihsingwu/CSD-Grid-Dual-Engine) — 雙引擎 CSD 參考套件
- [ANDES](https://github.com/CURENT/andes) — 電力系統動態仿真
- [TaiScience](https://taiscience.org) — CSD-EWS 極點 / 阻尼比教學
<img width="1440" height="1040" alt="image" src="https://github.com/user-attachments/assets/bb8348cc-fc40-47c5-b082-854d53a0437d" />  
Fig 5: FLSD-Net engine and Jacobian-CSD-NN. This System monitoring applied to a Kundur two-area 
power grid. Engine A (Jacobian damping ratio, PyTorch) and Engine B 
(low-frequency power ratio + spectral entropy, JAX) provide complementary 
early-warning signals before fault propagation across transmission buses.
---

## 授權

MIT License — 研究 / 教學用途；仿真結果不構成電網運行建議。
