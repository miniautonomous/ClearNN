"""
File: test_cnn_gradients.py

Description: Finite-difference validity check for the complete CNN backward pass.

Author: José Solomon, François Charette (miniautonomous@gmail.com)
"""
from functools import lru_cache
from typing import Tuple
import numpy as np
import pytest

# Local imports
from activation_functions import Activation
from cost_functions import BinaryCrossEntropy
from layers import ConvLayer, HiddenLayer
from network_wrappers import CnnWrapper
from finite_diff_utils import (
    central_difference,
    cosine_similarity,
    magnitude_ratio,
    relative_error
)

# Constants set for the unit tests (stride = kernel size, no padding, as in run_cnn())
IMAGE_DIMS = [8, 8]
KERNEL_DIMS = [2, 2]
N_KERNELS = 2
N_HIDDEN_NODES = 5
N_LABELS = 3
STRIDE = KERNEL_DIMS[0]
PADDING = 0

# Nodes produced by each kernel
N_NODES_PER_KERNEL = (1 + (IMAGE_DIMS[0] - KERNEL_DIMS[0] + 2 * PADDING) // STRIDE) * \
                     (1 + (IMAGE_DIMS[1] - KERNEL_DIMS[1] + 2 * PADDING) // STRIDE)
N_INPUT_NODES = N_KERNELS * N_NODES_PER_KERNEL
N_KERNEL_ELEMENTS = N_KERNELS * KERNEL_DIMS[0] * KERNEL_DIMS[1]

# Set the CNN block names
BLOCK_NAMES = ["Kernels", "Hidden", "Output"]

# Finite-difference step size
FD_STEP = 1e-5


def build_cnn(n_images: int, seed: int) -> Tuple[CnnWrapper, np.ndarray]:
    """
        Build the run_cnn() network with small dimensions, random pixels and one-hot labels.
    """
    np.random.seed(seed)
    images = np.random.uniform(0.0, 1.0, size=(n_images, IMAGE_DIMS[0] * IMAGE_DIMS[1]))
    labels = np.zeros((n_images, N_LABELS))
    labels[np.arange(n_images), np.random.randint(0, N_LABELS, n_images)] = 1.0
    train_set = (images, labels)

    # Layer definition
    cost_function = BinaryCrossEntropy(n_samples=n_images,
                                       n_labels=N_LABELS,
                                       ref_labels=labels)
    conv_layer = ConvLayer(n_images,
                           N_KERNELS, N_INPUT_NODES, IMAGE_DIMS, KERNEL_DIMS,
                           N_KERNEL_ELEMENTS, PADDING, STRIDE, train_set)
    hidden_layer = HiddenLayer(n_images, N_KERNELS, N_INPUT_NODES, N_NODES_PER_KERNEL,
                               N_HIDDEN_NODES, N_LABELS, Activation(), N_KERNEL_ELEMENTS,
                               cost_function, labels, train_set)

    # Weight initiation
    kernels = np.random.random(N_KERNEL_ELEMENTS)
    theta1 = np.random.uniform(-0.12, 0.12, size=N_HIDDEN_NODES * (N_INPUT_NODES + 1))
    theta2 = np.random.uniform(-0.12, 0.12, size=N_LABELS * (N_HIDDEN_NODES + 1))
    weights = np.concatenate((kernels, theta1, theta2))
    return CnnWrapper(conv_layer, hidden_layer, cost_function), weights


def block_bounds() -> Tuple[int, ...]:
    """
        Start and end index of each weight block within the 1-D weight array.
    """
    n_theta1 = N_HIDDEN_NODES * (N_INPUT_NODES + 1)
    n_theta2 = N_LABELS * (N_HIDDEN_NODES + 1)
    return (0, N_KERNEL_ELEMENTS, N_KERNEL_ELEMENTS + n_theta1,
            N_KERNEL_ELEMENTS + n_theta1 + n_theta2)


@lru_cache(maxsize=None)
def gradients(n_images: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """
        Analytic gradient (CnnWrapper.backprop) and its finite-difference counterpart.
        backprop() reuses the stored forward pass, so forward_prop() runs first (as in fmin_cg).
    """
    cnn, weights = build_cnn(n_images, seed)
    cnn.forward_prop(weights)
    analytic = np.asarray(cnn.backprop(weights), dtype=float)
    numerical = central_difference(cnn.evaluate_cf, weights, eps=FD_STEP)
    return analytic, numerical


@pytest.mark.parametrize("n_images", [1, 3])
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("block", range(len(BLOCK_NAMES)), ids=BLOCK_NAMES)
def test_block_gradient(n_images: int, seed: int, block: int) -> None:
    """
        Each weight block matches finite differences in direction (cosine) and
        size (magnitude ratio). n_images = 3 guards against batch-averaging bugs
        (such as a missing 1/n).
    """
    analytic, numerical = gradients(n_images, seed)
    bounds = block_bounds()
    a = analytic[bounds[block]:bounds[block + 1]]
    n = numerical[bounds[block]:bounds[block + 1]]
    name = BLOCK_NAMES[block]
    assert cosine_similarity(a, n) > 0.9999, f"{name}: gradient points the wrong way"
    assert abs(magnitude_ratio(a, n) - 1.0) < 1e-4, f"{name}: gradient has the wrong size"
    assert relative_error(a, n) < 1e-4, f"{name}: gradient entries disagree"


def test_gradient_length_matches_weights() -> None:
    """
        The backward pass returns exactly one gradient entry per network weight.
    """
    cnn, weights = build_cnn(n_images=2, seed=0)
    cnn.forward_prop(weights)
    assert np.asarray(cnn.backprop(weights)).shape == weights.shape


def test_repeated_calls_give_identical_gradients() -> None:
    """
        No state leaks between calls -- the optimizer evaluates the network many times.
    """
    cnn, weights = build_cnn(n_images=2, seed=0)
    cnn.forward_prop(weights)
    first = np.asarray(cnn.backprop(weights), dtype=float)
    for step in range(3):
        cnn.evaluate_cf(weights + 0.01 * (step + 1))
    cnn.forward_prop(weights)
    second = np.asarray(cnn.backprop(weights), dtype=float)
    np.testing.assert_array_equal(first, second)
