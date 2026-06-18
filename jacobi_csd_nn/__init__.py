"""
Jacobi CSD-NN — 電力系統軌跡 NN 的 Jacobian 阻尼比物理損失
TaiScience / CSD-Grid-Dual-Engine 參考實作
"""

from .loss import EngineAPhysicsLoss
from .model import TrajectoryPredictor
from ._stability import damping_ratios_from_eigenvalues, stable_jacobian_eigvals

__all__ = [
    "TrajectoryPredictor",
    "EngineAPhysicsLoss",
    "stable_jacobian_eigvals",
    "damping_ratios_from_eigenvalues",
]

__version__ = "0.1.0"
