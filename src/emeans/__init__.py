"""e-means: EMA mini-batch k-means as a scikit-learn compatible estimator.

Reimplementation of Bessa et al. (2026), arXiv:2611.09501, in NumPy only.
"""

from .estimator import EMeans

__all__ = ["EMeans"]
__version__ = "0.1.0.dev0"
