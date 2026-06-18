"""
向後相容：原 jacobi_CSD.py 單檔入口。
請改用 `from jacobi_csd_nn import ...` 或 `pip install -e .`
"""

from jacobi_csd_nn import (
    EngineAPhysicsLoss,
    TrajectoryPredictor,
    damping_ratios_from_eigenvalues,
    stable_jacobian_eigvals,
)

__all__ = [
    "TrajectoryPredictor",
    "EngineAPhysicsLoss",
    "stable_jacobian_eigvals",
    "damping_ratios_from_eigenvalues",
]

if __name__ == "__main__":
    from examples.smoke_test import main

    main()
