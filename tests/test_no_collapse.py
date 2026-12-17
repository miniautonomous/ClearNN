"""
File: test_no_collapse.py

Description: Guards against ViT training collapse;
             monitors FullyConnected layer's input sigmoid saturation.

Author: José Solomon, François Charette (miniautonomous@gmail.com)
"""
from typing import Tuple

import numpy as np
import pytest

from layers import (
    AttentionLayer,
    EmbeddingLayer,
    FullyConnectedLayer,
    LayerNormalization,
    MlpLayer
)

# Setting the same as the network driver ViT implementation.
N_IMAGES = 3
N_PATCHES = 4
PATCH_SIZE = 100
EMBEDDING_SIZE = 80
MLP_OUTPUT = 80
N_LABELS = 10

# Limits for the difference
MAX_SATURATED_FRACTION = 0.10
MIN_OUTPUT_SPREAD = 1E-3


def initial_state(seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """
        Forward pass at initialization: returns the FullyConnected layer's input activations
        and the network output, for random pixel patches.
    """
    np.random.seed(seed)
    encoder = [
        EmbeddingLayer(n_images=N_IMAGES,
                       n_patches=N_PATCHES,
                       patch_size=PATCH_SIZE,
                       embedding_output_size=EMBEDDING_SIZE,
                       descriptor="embedding"),
        LayerNormalization(n_images=N_IMAGES,
                           layer_dimension=EMBEDDING_SIZE,
                           n_image_patches=N_PATCHES,
                           descriptor="layer_norm_1"),
        AttentionLayer(n_images=N_IMAGES,
                       image_embedding_size=EMBEDDING_SIZE,
                       qkv_dimension=EMBEDDING_SIZE,
                       n_image_patches=N_PATCHES,
                       descriptor="attention"),
        LayerNormalization(n_images=N_IMAGES,
                           layer_dimension=EMBEDDING_SIZE,
                           n_image_patches=N_PATCHES,
                           descriptor="layer_norm_2"),
        MlpLayer(n_images=N_IMAGES,
                 n_input_nodes=EMBEDDING_SIZE,
                 mlp_nodes=EMBEDDING_SIZE,
                 output_nodes=MLP_OUTPUT,
                 descriptor="mlp"),
    ]
    classifier = FullyConnectedLayer(n_images=N_IMAGES, n_input_nodes=N_PATCHES * MLP_OUTPUT,
                                     n_output_nodes=N_LABELS,
                                     n_hidden_nodes=N_PATCHES * EMBEDDING_SIZE,
                                     descriptor="fully_connected")
    encoder_weights = [layer.initiate_theta_values for layer in encoder]
    classifier_weights = classifier.initiate_theta_values

    activations = np.random.uniform(0.0, 1.0, size=(N_IMAGES, N_PATCHES, PATCH_SIZE))
    for layer, weights in zip(encoder, encoder_weights):
        activations = np.asarray(layer.forward_prop(weights, activations))
    output = np.asarray(classifier.forward_prop(classifier_weights, activations))
    return activations, output


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fully_connected_input_is_not_saturated(seed: int) -> None:
    # Check none of the FullyConnected layer's input sigmoids start pinned at 0 or 1.
    activations, _ = initial_state(seed)
    sigmoid = 1.0 / (1.0 + np.exp(-activations.reshape(N_IMAGES, -1)))
    saturated = np.mean((sigmoid > 0.999) | (sigmoid < 0.001))
    assert saturated < MAX_SATURATED_FRACTION, f"{saturated:.0%} of the sigmoid inputs saturated"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_output_depends_on_the_input_image(seed: int) -> None:
    # Different images give noticeably different outputs at initialization.
    _, output = initial_state(seed)
    spread = float(np.mean(np.std(output, axis=0)))
    assert spread > MIN_OUTPUT_SPREAD, f"outputs nearly identical across images ({spread:.1e})"
