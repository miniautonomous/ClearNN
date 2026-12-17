"""
File: test_shapes.py

Description: Forward- and backward-pass shape checks for every ClearNN layer used by the ViT
             (Chapter 5) and the CNN (Chapter 3). A shape error is the most common way a
             change breaks a network, and these tests name the layer that broke.

Author: José Solomon, François Charette (miniautonomous@gmail.com)
"""
from typing import List, Tuple
import numpy as np
import pytest

# Local imports
from activation_functions import Activation
from cost_functions import BinaryCrossEntropy
from layers import (
    AttentionLayer,
    BaseLayer,
    ConvLayer,
    EmbeddingLayer,
    FullyConnectedLayer,
    HiddenLayer,
    LayerNormalization,
    MlpLayer
)

"""
    Shared constants
"""
# Used by both the CNN and the ViT tests
N_IMAGES = 3
N_LABELS = 2

"""
    CNN constants
"""
# CNN dimensions (stride = kernel size, no padding, as in run_cnn())
IMAGE_DIMS = [6, 8]
KERNEL_DIMS = [2, 2]
N_KERNELS = 3
N_HIDDEN_NODES = 4
N_NODES_PER_KERNEL = (IMAGE_DIMS[0] // KERNEL_DIMS[0]) * (IMAGE_DIMS[1] // KERNEL_DIMS[1])
N_KERNEL_ELEMENTS = N_KERNELS * KERNEL_DIMS[0] * KERNEL_DIMS[1]

"""
    ViT constants
"""
# ViT dimensions (deliberately all different, so a swapped axis cannot go unnoticed)
N_PATCHES = 4
PATCH_SIZE = 6
EMBEDDING_SIZE = 5
MLP_OUTPUT = 7

# Set layer names in ViT
VIT_LAYER_NAMES = ["Embedding", "LayerNorm", "Attention", "MLP", "FullyConnected"]

# Expected (input, output) shape of each ViT layer
VIT_SHAPES = [
    ((N_IMAGES, N_PATCHES, PATCH_SIZE), (N_IMAGES, N_PATCHES, EMBEDDING_SIZE)),
    ((N_IMAGES, N_PATCHES, EMBEDDING_SIZE), (N_IMAGES, N_PATCHES, EMBEDDING_SIZE)),
    ((N_IMAGES, N_PATCHES, EMBEDDING_SIZE), (N_IMAGES, N_PATCHES, EMBEDDING_SIZE)),
    ((N_IMAGES, N_PATCHES, EMBEDDING_SIZE), (N_IMAGES, N_PATCHES, MLP_OUTPUT)),
    ((N_IMAGES, N_PATCHES, MLP_OUTPUT), (N_IMAGES, N_LABELS)),
]


# CNN functions & tests
def cnn_layers() -> Tuple[ConvLayer, HiddenLayer, np.ndarray]:
    """
        The run_cnn() layers on random pixels, with weights laid out as in 'network_driver.py'.
    """
    np.random.seed(0)
    n_input_nodes = N_KERNELS * N_NODES_PER_KERNEL
    images = np.random.uniform(0.0, 1.0, size=(N_IMAGES, IMAGE_DIMS[0] * IMAGE_DIMS[1]))
    labels = np.eye(N_LABELS)[np.random.randint(0, N_LABELS, N_IMAGES)]
    train_set = (images, labels)
    cost_function = BinaryCrossEntropy(n_samples=N_IMAGES, n_labels=N_LABELS, ref_labels=labels)
    conv_layer = ConvLayer(N_IMAGES, N_KERNELS, n_input_nodes, IMAGE_DIMS, KERNEL_DIMS,
                           N_KERNEL_ELEMENTS, 0, KERNEL_DIMS[0], train_set)
    hidden_layer = HiddenLayer(N_IMAGES, N_KERNELS, n_input_nodes, N_NODES_PER_KERNEL,
                               N_HIDDEN_NODES, N_LABELS, Activation(), N_KERNEL_ELEMENTS,
                               cost_function, labels, train_set)
    weights = np.concatenate((np.random.random(N_KERNEL_ELEMENTS),
                              np.random.uniform(-0.12, 0.12,
                                                N_HIDDEN_NODES * (n_input_nodes + 1)),
                              np.random.uniform(-0.12, 0.12, N_LABELS * (N_HIDDEN_NODES + 1))))
    return conv_layer, hidden_layer, weights


def test_conv_layer_shapes() -> None:
    """
        The conv layer returns, per image, one value per kernel position for every kernel, plus
        the image patch under each kernel position (used later for the kernel gradient).
    """
    conv_layer, _, weights = cnn_layers()
    conv_output, patches = conv_layer.forward_prop(weights)
    assert np.asarray(conv_output).shape == (N_IMAGES, N_KERNELS * N_NODES_PER_KERNEL)
    assert len(patches) == N_IMAGES
    for image_patches in patches:
        assert np.asarray(image_patches).shape == (N_KERNELS * N_NODES_PER_KERNEL,
                                                   KERNEL_DIMS[0] * KERNEL_DIMS[1])


def test_hidden_layer_shapes() -> None:
    """
        The hidden layer returns one probability per label per image, and one gradient entry
        per network weight.
    """
    conv_layer, hidden_layer, weights = cnn_layers()
    conv_output, patches = conv_layer.forward_prop(weights)
    output = np.asarray(hidden_layer.forward_prop(weights, conv_output))
    assert output.shape == (N_IMAGES, N_LABELS)
    assert np.all((output > 0.0) & (output < 1.0))
    assert np.asarray(hidden_layer.backprop(weights, patches)).shape == weights.shape


# ViT functions & tests
def vit_layers() -> List[BaseLayer]:
    """
        The ViT layers in run_vit() order, sized so each layer's output feeds the next.
    """
    vit_architecture = [
        EmbeddingLayer(n_images=N_IMAGES,
                       n_patches=N_PATCHES,
                       patch_size=PATCH_SIZE,
                       embedding_output_size=EMBEDDING_SIZE,
                       descriptor=VIT_LAYER_NAMES[0]),
        LayerNormalization(n_images=N_IMAGES,
                           layer_dimension=EMBEDDING_SIZE,
                           n_image_patches=N_PATCHES,
                           descriptor=VIT_LAYER_NAMES[1]),
        AttentionLayer(n_images=N_IMAGES,
                       image_embedding_size=EMBEDDING_SIZE,
                       qkv_dimension=EMBEDDING_SIZE,
                       n_image_patches=N_PATCHES,
                       descriptor=VIT_LAYER_NAMES[2]),
        MlpLayer(n_images=N_IMAGES,
                 n_input_nodes=EMBEDDING_SIZE,
                 mlp_nodes=EMBEDDING_SIZE,
                 output_nodes=MLP_OUTPUT,
                 descriptor=VIT_LAYER_NAMES[3]),
        FullyConnectedLayer(n_images=N_IMAGES,
                            n_input_nodes=N_PATCHES * MLP_OUTPUT,
                            n_output_nodes=N_LABELS,
                            n_hidden_nodes=N_PATCHES * EMBEDDING_SIZE,
                            descriptor=VIT_LAYER_NAMES[4]),
    ]
    return vit_architecture


@pytest.mark.parametrize("index", range(len(VIT_LAYER_NAMES)), ids=VIT_LAYER_NAMES)
def test_vit_layer_shapes(index: int) -> None:
    """
        Each ViT layer returns the expected output shape, one gradient entry per weight, and
        (except the first layer) a gradient for the previous layer shaped like its input.
    """
    np.random.seed(0)
    layer = vit_layers()[index]
    input_shape, output_shape = VIT_SHAPES[index]
    name = VIT_LAYER_NAMES[index]
    theta = layer.initiate_theta_values
    output = np.asarray(layer.forward_prop(theta, np.random.uniform(0.0, 1.0, input_shape)))
    assert output.shape == output_shape, f"{name}: forward output {output.shape}"

    d_theta = np.asarray(layer.backprop(theta, np.random.uniform(-1.0, 1.0, output_shape)))
    assert d_theta.shape == theta.shape, f"{name}: {d_theta.shape} gradients, {theta.shape} weights"
    if index > 0:
        d_x = np.asarray(layer.dgrads_wrt_activations)
        assert d_x.shape == input_shape, f"{name}: passed-back gradient {d_x.shape}"


def test_vit_layers_chain() -> None:
    """
        The full ViT stack runs end to end and returns one probability per label per image.
    """
    np.random.seed(0)
    activations = np.random.uniform(0.0, 1.0, (N_IMAGES, N_PATCHES, PATCH_SIZE))
    for layer in vit_layers():
        activations = np.asarray(layer.forward_prop(layer.initiate_theta_values, activations))
    assert activations.shape == (N_IMAGES, N_LABELS)
    assert np.all((activations > 0.0) & (activations < 1.0))
