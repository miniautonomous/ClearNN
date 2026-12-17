"""
File: finite_diff_utils.py

Description: Applies the finite difference method to validate backpropagation implementations.

Author: José Solomon, François Charette (miniautonomous@gmail.com)
"""
from typing import Callable
import numpy as np


def central_difference(
    func: Callable[[np.ndarray], float], x: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """
        Apply finite differencing to verify gradient numerically.
    """
    grad = np.zeros_like(x, dtype=float)
    for idx in np.ndindex(x.shape):
        x_plus, x_minus = x.copy(), x.copy()
        x_plus[idx] += eps
        x_minus[idx] -= eps
        grad[idx] = (func(x_plus) - func(x_minus)) / (2 * eps)
    return grad


def relative_error(analytic: np.ndarray, numerical: np.ndarray) -> float:
    """
        Determine the maximum relative error.
    """
    analytic, numerical = np.ravel(analytic), np.ravel(numerical)
    return float(np.max(np.abs(analytic - numerical)) / max(np.max(np.abs(numerical)), 1e-12))


def cosine_similarity(analytic: np.ndarray, numerical: np.ndarray) -> float:
    """
        Calculate the cosine similarity of two arrays.
    """
    analytic, numerical = np.ravel(analytic), np.ravel(numerical)
    return float(
        analytic @ numerical / (np.linalg.norm(analytic) * np.linalg.norm(numerical) + 1e-300)
    )


def magnitude_ratio(analytic: np.ndarray, numerical: np.ndarray) -> float:
    """
        Ratio of the two gradients' magnitudes (norms);
        1.0 means equal size, which catches scaling bugs like 1/n.
    """
    return float(
        np.linalg.norm(np.ravel(analytic)) / (np.linalg.norm(np.ravel(numerical)) + 1e-300)
    )
