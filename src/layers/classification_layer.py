# linear_layer.py
#
# Description: Implements a linear layer
#
# Author: Jose Solomon (miniautonomous@gmail.com)
# Standard imports
import numpy as np

# Local imports
from activation_functions import Activation
from layers import BaseLayer


class ClassificationLayer(BaseLayer):
    def __init__(self, n_images: int,
                 n_input_nodes: int,
                 n_patches: int,
                 descriptor: str = '_ClassificationBlock'):
        super().__init__(n_images, 0, n_input_nodes)
        # Layer descriptor (used as a layer identifier)
        self._descriptor = descriptor

        # Number of patches
        self._n_patches = n_patches

        # Create a vectorized sigmoid function
        self._vectorized_sigmoid_activation = np.vectorize(Activation.sigmoid_function)

        # Forward activations to be stored for back prop
        self._input_activations = []

    def __str__(self):
        return print(f'Linear Layer: {self._descriptor}')

    def forward_prop(self, theta_values: np.ndarray, prior_layer_activations: np.array):
        # @Todo: Not sure yet if this will be a permanent feature, but here it is for now
        self.__str__()

        # Unpack weights
        block_matrix = self.unpack_weights(theta_values)

        # Expand and store input activation values (used in backprop)
        self._input_activations = prior_layer_activations

        # Classification construction
        final_output = []
        for i in range(self.n_images):
            # Classification construct
            classification_output = np.matmul(block_matrix, prior_layer_activations[i])
            # Apply a sigmoid function
            classification_output = self._vectorized_sigmoid_activation(classification_output)
            final_output.append(classification_output)

        # Final output of the network (ViT + Outlet)
        return np.squeeze(np.asarray(final_output), axis=1)

    def backprop(self, theta_values: np.ndarray, prior_layer_loss: np.ndarray):
        # Unpack the weights
        block_matrix = self.unpack_weights(theta_values)

        # Accumulate errors wrt to weights of the classification block
        d0 = 0.0
        # Accumulate errors wrt to activations
        d1 = []

        # Classification block error
        for i in range(self.n_images):
            # Gradient with respect to weights of the classification block
            delta_0 = np.matmul(prior_layer_loss[i], np.transpose(self._input_activations[i]))

            # Gradient with respect to activation of the classification block
            class_block_activation = np.matmul(np.transpose(block_matrix), np.expand_dims(prior_layer_loss[i], axis=0))

            ''' Accumulate errors wrt to classification block'''
            d0 += delta_0

            ''' Store activation deltas '''
            d1.append(class_block_activation)

        """
            Store the deltas with respect to activations as a loss function for the
            prior layer in the network.
        """
        self.dgrads_wrt_activations = np.asarray(d1)

        # Scale by number of instances
        d_grad0 = np.multiply(1 / self.n_images, d0)

        # Flatten the gradients
        d_grads = d_grad0.flatten('F')

        # Return the gradients as a single vector
        return d_grads

    @property
    def initiate_theta_values(self):
        # Block matrix
        block_matrix = np.ones((1, self._n_patches))

        # Flatten the block
        block_matrix = block_matrix.flatten('F')

        # Return the block matrix
        return block_matrix

    def unpack_weights(self, theta_values: np.ndarray):
        # Reshape the block matrix
        weights = theta_values.reshape(1, self._n_patches, order='F')
        return weights
