"""
fully_connected_layers.py

Description: Implements a fully-connected layer.

Note: Similar to the linear_layer implementation, but incorporates the hidden
layer directly as well as the activation function.

Author: Jose Solomon, Francois Charette (miniautonomous@gmail.com)
"""
import numpy as np

# Local imports
from activation_functions import Activation
from layers import BaseLayer


class FullyConnectedLayer(BaseLayer):
    def __init__(self, n_images: int,
                 n_input_nodes: int,
                 n_output_nodes: int,
                 n_hidden_nodes: int,
                 descriptor: str):
        super().__init__(n_images=n_images,
                         n_kernels=0,
                         n_input_nodes=n_input_nodes)
        # Set the output nodes
        self.n_output_nodes = n_output_nodes

        # Hidden layer
        self.n_hidden_nodes = n_hidden_nodes

        # Layer descriptor (used as a layer identifier)
        self._descriptor = descriptor

        # Number of weights for the input layer
        self._n_input_weights = None

        # Utilize the sigmoid activation for this layer
        sigmoid_act = Activation()

        # Create a vectorized sigmoid function
        self._vectorized_sigmoid_activation = (
            np.vectorize(sigmoid_act.sigmoid_function))

        # Create a vectorized implementation of its derivative
        self._grad_sigmoid_activation = np.vectorize(sigmoid_act.grad_sigmoid)

        # Values that need to be stored for backprop
        self._act_input_shape = []
        self._a1 = None
        self._a2 = None
        self._z1 = None

        # Forward activations to be stored for back prop
        self._input_activations = None

        # Reconstruction shape for activations
        self._reconstruction_shape = None

    def __str__(self):
        return print(f'Fully-connected Layer: {self._descriptor}')

    def forward_prop(self, theta_values: np.ndarray,
                     prior_layer_activations: np.ndarray):
        # Record shape for reconstruction
        self._reconstruction_shape = (prior_layer_activations.shape[1],
                                      prior_layer_activations.shape[2])

        # Approach One: Flatten the input of all processed patches
        flat_input_activation = (
            prior_layer_activations.reshape(-1,
                                            self._reconstruction_shape[0] *
                                            self._reconstruction_shape[1]))

        # Store for backprop
        self._input_activations = flat_input_activation

        # Unpack weights
        input_weights, output_weights = self.unpack_weights(theta_values)
        """
            We are going to implement this fully connected layer in two stages:
            feeding into the hidden-layer, and then feeding out. We will be 
            using the sigmoid activation function feeding into and out of the 
            layer. We will not use a bias term.
        """
        ''' Into the hidden layer'''
        # Apply sigmoid activation
        sigmoid_input_activation = (
            self._vectorized_sigmoid_activation(flat_input_activation))
        # Sum product
        z1 = sigmoid_input_activation.dot(np.transpose(input_weights))

        '''Out of the hidden layer'''
        # Apply sigmoid activation
        sigmoid_output_activation = self._vectorized_sigmoid_activation(z1)
        # Sum product
        z2 = sigmoid_output_activation.dot(np.transpose(output_weights))
        # Final output
        output = self._vectorized_sigmoid_activation(z2)

        # Store for backprop
        self._a1 = sigmoid_input_activation
        self._a2 = sigmoid_output_activation
        self._z1 = z1

        return output

    def backprop(self, theta_values: np.ndarray, prior_layer_loss: np.ndarray):
        # Un-pack weights
        input_weights, output_weights = self.unpack_weights(theta_values)

        # Accumulate errors with respect to weights
        d0 = 0.0
        d1 = 0.0
        # Accumulate errors with respect to activations
        d2 = []

        for i in range(self.n_images):
            ''' Calculate required errors '''
            # Input to hidden layer error
            input_layer_error = (
                np.multiply(np.dot(np.transpose(output_weights),
                                   prior_layer_loss[i, :]),
                            self._grad_sigmoid_activation(self._z1[i, :])))

            # Activation error
            activation_error = (
                np.multiply(np.dot(np.transpose(input_weights),
                                   np.transpose(input_layer_error)),
                self._grad_sigmoid_activation(self._input_activations[i, :])))

            ''' Accumulate errors wrt weights '''
            # Error for the input into the hidden layer
            d0 = d0 + np.outer(input_layer_error, self._a1[i])
            # Error for the output of the hidden layer
            d1 = d1 + np.outer(np.transpose(prior_layer_loss[i]), self._a2[i])

            ''' Store activation deltas '''
            d2.append(activation_error)

        # Scale the errors
        d_grad0 = np.multiply(1 / self.n_images, d0)
        d_grad1 = np.multiply(1 / self.n_images, d1)

        """
            Store the deltas with respect to activations as a loss function
            for the prior layer in the network, and then reshape them
        """
        self.dgrads_wrt_activations = (
            np.asarray(d2).
            reshape(-1, self._reconstruction_shape[0],
                    self._reconstruction_shape[1]))

        # Flatten
        d_grad0 = d_grad0.flatten('F')
        d_grad1 = d_grad1.flatten('F')
        dgrads = np.concatenate((d_grad0, d_grad1), axis=0)

        return dgrads

    @property
    def initiate_theta_values(self):
        """
            We have to create two sets of weights: one going into
            the hidden layer and one going out of it.
        """
        random_range = 0.5
        # Weights going into the layer
        input_weights = np.random.uniform(-random_range, random_range,
                                          size=(self.n_hidden_nodes,
                                                self.n_input_nodes))
        # Weights going out of the layer
        output_weights = np.random.uniform(-random_range, random_range,
                                           size=(self.n_output_nodes,
                                                 self.n_hidden_nodes))

        # Flatten both sets of weights and hand it off
        input_weights = input_weights.flatten('F')
        output_weights = output_weights.flatten('F')

        # Determine the weight split
        self._n_input_weights = len(input_weights)

        # Concatenate both sets of weights
        total_weights = np.concatenate((input_weights, output_weights),
                                       axis=0)

        # Return the total weights
        return total_weights

    def unpack_weights(self, theta_values: np.ndarray):
        """
            Unpack both sets of weights: the input set of weights
            and the output set of weights
        """
        # Get the input weights
        input_weights = theta_values[:self._n_input_weights]

        # Get the output weights
        output_weights = theta_values[self._n_input_weights:]

        # Reshape them and return them
        input_weights = input_weights.reshape(self.n_hidden_nodes,
                                              self.n_input_nodes, order='F')
        output_weights = output_weights.reshape(self.n_output_nodes,
                                                self.n_hidden_nodes, order='F')

        return input_weights, output_weights
