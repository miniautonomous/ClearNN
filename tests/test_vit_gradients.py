"""
File: test_vit_gradients.py

Description: Finite-difference validity check for the complete ViT backward pass.
            Each layer's contribution to the gradient is checked separately, so a
            failure names the layer.

Author: José Solomon, François Charette (miniautonomous@gmail.com)
"""
from functools import lru_cache
from typing import List, Tuple
import numpy as np
import pytest

# Local imports
from cost_functions import BinaryCrossEntropy
from graph import DoublyLinkedList
from layers import (
    AttentionLayer,
    EmbeddingLayer,
    FullyConnectedLayer,
    LayerNormalization,
    MlpLayer
)
from network_wrappers import VitWrapper
from finite_diff_utils import (
    central_difference,
    cosine_similarity,
    magnitude_ratio,
    relative_error
)

# Constants set for the unit tests
N_PATCHES = 3
PATCH_SIZE = 6
EMBEDDING_SIZE = 4
MLP_OUTPUT = 4
N_LABELS = 3

# Set layer names
LAYER_NAMES = ["Embedding", "LayerNorm_1", "Attention", "LayerNorm_2", "MLP", "FullyConnected"]


# Finite-difference step size
FD_STEP = 1e-4


def build_vit(n_images: int, seed: int) -> Tuple[VitWrapper, np.ndarray, List[int]]:
    # Build the run_vit() stack with small dimensions, random patches and one-hot labels.
    np.random.seed(seed)
    layers = [
        EmbeddingLayer(n_images=n_images,
                       n_patches=N_PATCHES,
                       patch_size=PATCH_SIZE,
                       embedding_output_size=EMBEDDING_SIZE,
                       descriptor=LAYER_NAMES[0]),
        LayerNormalization(n_images=n_images,
                           layer_dimension=EMBEDDING_SIZE,
                           n_image_patches=N_PATCHES,
                           descriptor=LAYER_NAMES[1]),
        AttentionLayer(n_images=n_images,
                       image_embedding_size=EMBEDDING_SIZE,
                       qkv_dimension=EMBEDDING_SIZE,
                       n_image_patches=N_PATCHES,
                       descriptor=LAYER_NAMES[2]),
        LayerNormalization(n_images=n_images,
                           layer_dimension=EMBEDDING_SIZE,
                           n_image_patches=N_PATCHES,
                           descriptor=LAYER_NAMES[3]),
        MlpLayer(n_images=n_images,
                 n_input_nodes=EMBEDDING_SIZE,
                 mlp_nodes=EMBEDDING_SIZE,
                 output_nodes=MLP_OUTPUT,
                 descriptor=LAYER_NAMES[4]),
        FullyConnectedLayer(n_images=n_images,
                            n_input_nodes=N_PATCHES * MLP_OUTPUT,
                            n_output_nodes=N_LABELS,
                            n_hidden_nodes=N_PATCHES * EMBEDDING_SIZE,
                            descriptor=LAYER_NAMES[5]),
    ]
    network_graph = DoublyLinkedList()
    weights: List[np.ndarray] = []
    weight_splits: List[int] = []
    for layer in layers:
        network_graph.push_back(layer)
        layer_weights = layer.initiate_theta_values
        weights.append(layer_weights)
        weight_splits.append(layer_weights.shape[0] + (weight_splits[-1] if weight_splits else 0))

    patches = np.random.uniform(0.0, 1.0, size=(n_images, N_PATCHES, PATCH_SIZE))
    labels = np.zeros((n_images, N_LABELS))
    labels[np.arange(n_images), np.random.randint(0, N_LABELS, n_images)] = 1.0
    loss_function = BinaryCrossEntropy(n_samples=n_images, n_labels=N_LABELS, ref_labels=labels)

    vit = VitWrapper(network_head_node=network_graph.head, network_tail_node=network_graph.tail,
                     input_data=patches, cost_function=loss_function, weight_splits=weight_splits)
    return vit, np.concatenate(weights).astype(float), weight_splits


@lru_cache(maxsize=None)
def gradients(n_images: int, seed: int) -> Tuple[np.ndarray, np.ndarray, Tuple[int, ...]]:
    """
        Analytic gradient (VitWrapper.backprop) and its finite-difference counterpart.
    """
    vit, weights, weight_splits = build_vit(n_images, seed)
    analytic = np.asarray(vit.backprop(weights), dtype=float)
    numerical = central_difference(vit.evaluate_cost_function, weights, eps=FD_STEP)
    return analytic, numerical, tuple([0] + weight_splits)


@pytest.mark.parametrize("n_images", [1, 3])
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("block", range(len(LAYER_NAMES)), ids=LAYER_NAMES)
def test_layer_gradient(n_images: int, seed: int, block: int) -> None:
    """
        Each layer's gradient block matches finite differences in direction (cosine) and size
        (magnitude ratio).
    """
    analytic, numerical, bounds = gradients(n_images, seed)
    a = analytic[bounds[block]:bounds[block + 1]]
    n = numerical[bounds[block]:bounds[block + 1]]
    name = LAYER_NAMES[block]
    assert cosine_similarity(a, n) > 0.9999, f"{name}: gradient points the wrong way"
    assert abs(magnitude_ratio(a, n) - 1.0) < 1e-3, f"{name}: gradient has the wrong size"
    assert relative_error(a, n) < 1e-3, f"{name}: gradient entries disagree"


def test_gradient_length_matches_weights() -> None:
    """
        The backward pass returns exactly one gradient entry per network weight.
    """
    vit, weights, _ = build_vit(n_images=2, seed=0)
    assert np.asarray(vit.backprop(weights)).shape == weights.shape


def test_repeated_calls_give_identical_gradients() -> None:
    """
        No state leaks between calls -- the optimizer evaluates the network many times.
    """
    vit, weights, _ = build_vit(n_images=2, seed=0)
    first = np.asarray(vit.backprop(weights), dtype=float)
    for step in range(3):
        vit.evaluate_cost_function(weights + 0.01 * (step + 1))
    second = np.asarray(vit.backprop(weights), dtype=float)
    np.testing.assert_array_equal(first, second)
