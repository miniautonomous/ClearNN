"""
File: test_layernorm.py

Description: Finite difference check for the layer normalization backward pass. (Chapter 5)

Author: José Solomon, François Charette (miniautonomous@gmail.com)
"""
from typing import Optional, Tuple
import numpy as np
import pytest

# Local imports
from layers import LayerNormalization
from finite_diff_utils import central_difference, relative_error

N_IMAGES, N_PATCHES, DIM = 2, 3, 5


def build(seed: int,
          epsilon: Optional[float] = None) -> Tuple[LayerNormalization, np.ndarray,
                                                    np.ndarray, np.ndarray]:
    np.random.seed(seed)
    layer = LayerNormalization(n_images=N_IMAGES,
                               layer_dimension=DIM,
                               n_image_patches=N_PATCHES,
                               descriptor='test')
    if epsilon is not None:
        layer._epsilon = epsilon
    # Also sets _weight_len, which unpack_weights needs
    theta = layer.initiate_theta_values.astype(float)
    theta = np.random.uniform(0.5, 1.5, size=theta.shape)
    x = np.random.uniform(-2.0, 2.0, size=(N_IMAGES, N_PATCHES, DIM))
    r = np.random.uniform(-1.0, 1.0, size=(N_IMAGES, N_PATCHES, DIM))
    return layer, theta, x, r


def analytic_gradients(layer: LayerNormalization, theta: np.ndarray, x: np.ndarray,
                       r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    layer.forward_prop(theta, x)
    d_theta = np.asarray(layer.backprop(theta, r), dtype=float)
    d_x = np.asarray(layer.dgrads_wrt_activations, dtype=float).reshape(x.shape)
    return d_theta, d_x


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gamma_and_beta_gradients(seed: int) -> None:
    layer, theta, x, r = build(seed)
    d_theta, _ = analytic_gradients(layer, theta, x, r)
    numerical = central_difference(
        lambda t: np.sum(r * layer.forward_prop(t, x)) / N_IMAGES, theta
    )   # averaged
    half = theta.size // 2
    # dL/dgamma
    assert relative_error(d_theta[:half], numerical[:half]) < 1e-6
    # dL/dbeta
    assert relative_error(d_theta[half:], numerical[half:]) < 1e-6


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_activation_gradient_exact(seed: int) -> None:
    # Set the epsilon to 0 to get the exact function the Jacobian was derived for
    layer, theta, x, r = build(seed, epsilon=0.0)
    _, d_x = analytic_gradients(layer, theta, x, r)
    numerical = central_difference(
        lambda xx: np.sum(r * layer.forward_prop(theta, xx)), x
    )
    assert relative_error(d_x, numerical) < 1e-6


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_activation_gradient_with_default_epsilon(seed: int) -> None:
    layer, theta, x, r = build(seed)
    _, d_x = analytic_gradients(layer, theta, x, r)
    numerical = central_difference(
        lambda xx: np.sum(r * layer.forward_prop(theta, xx)), x
    )  # per image, no 1/n
    assert relative_error(d_x, numerical) < 1e-3


def test_repeated_calls_give_identical_gradients() -> None:
    # Check for state leaks
    layer, theta, x, r = build(0)
    first = analytic_gradients(layer, theta, x, r)
    for _ in range(3):
        layer.forward_prop(theta + 0.1, x * 0.5)
    second = analytic_gradients(layer, theta, x, r)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
