"""
linear_layer.py

Description: Implements a linear layer

Author: Jose Solomon, Francois Charette (miniautonomous@gmail.com)
"""
import numpy as np

# Local imports
from layers import BaseLayer


class LinearLayer(BaseLayer):
    def __init__(self, n_images: int,
                 n_input_nodes: int,
                 n_output_nodes: int,
                 descriptor: str):
        super().__init__(n_images, 0, n_input_nodes)
        # Number of output nodes
        self.n_output_nodes = n_output_nodes

        # Layer descriptor (used as a layer identifier)
        self._descriptor = descriptor

        # Length of flatten weight array
        self._len_weight_matrix = self.n_output_nodes * self.n_input_nodes

        # Forward activations to be stored for back prop
        self._input_activations = None

    def __str__(self):
        return print(f'Linear Layer: {self._descriptor}')

    def forward_prop(self, theta_values: np.ndarray,
                     prior_layer_activations: np.ndarray):
        # Store input activation values (used in backprop)
        self._input_activations = prior_layer_activations

        # Unpack weights
        linear_weights = self.unpack_weights(theta_values)

        # Store forward activations
        forward_activations = []

        # Go through each image
        for i in range(self.n_images):
            forward_activations.append(np.matmul(prior_layer_activations[i],
                                                 linear_weights))

        # Return the linear product
        return np.asarray(forward_activations)

    def backprop(self, theta_values: np.ndarray, prior_layer_loss: np.ndarray):
        # Unpack weights
        linear_weights = self.unpack_weights(theta_values)

        # Accumulate errors with respect to weights & biases
        d0 = 0.0
        # Accumulate errors with respect to activations, (these are not summed)
        d1 = []

        for i in range(self.n_images):
            # Derivative with respect to weights
            weight_delta = np.matmul(np.transpose(self._input_activations[i]),
                                     prior_layer_loss[i])

            # Derivative with respect to activations
            activation_delta = np.matmul(prior_layer_loss[i],
                                         np.transpose(linear_weights))

            ''' Accumulate errors wrt weights and biases '''
            d0 = d0 + weight_delta

            ''' Store activation deltas '''
            d1.append(activation_delta)

        # Scale results with respect to weights and biases
        d_grad_wrt_w_0 = np.multiply(1 / self.n_images, d0)

        """
            Store the deltas with respect to activations as a loss
            function for the prior layer in the network.
        """
        self.dgrads_wrt_activations = np.asarray(d1)

        # Flatten gradients
        d_grads = d_grad_wrt_w_0.flatten('F')

        # Return the gradient as a single vector
        return d_grads

    @property
    def initiate_theta_values(self):
        # Initialize a random vector of floats of a given length
        bound = 1.0 / np.sqrt(self.n_input_nodes)
        linear_weights = np.random.uniform(low=-bound,
                                           high=bound,
                                           size=(self.n_input_nodes,
                                                 self.n_output_nodes))

        # Flatten the weights
        linear_weights = linear_weights.flatten('F')

        # Concatenate
        return linear_weights, len(linear_weights)

    def unpack_weights(self, theta_values: np.ndarray):
        # Reshape the linear weights into a matrix
        weights = theta_values.reshape(self.n_input_nodes,
                                       self.n_output_nodes,
                                       order='F')

        return weights
