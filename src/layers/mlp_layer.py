# mlp_layer.py
#
# Description: Implements a multilayer perceptron head layer for a
#              ViT.
#
# Author: Jose Solomon (miniautonomous@gmail.com)
# Standard imports
import numpy as np

# Local imports
from activation_functions import Activation
from layers import BaseLayer, LinearLayer


class MlpLayer(BaseLayer):
    def __init__(self, n_images: int,
                 n_input_nodes: int,
                 mlp_nodes: int,
                 output_nodes: int,
                 descriptor: str):
        """
            This layer implements a multilayer perceptron.

            By default, it is implemented as a sequential functional based on:
                1) Linear layer (input to head)
                2) GeLu activation layer
                3) Linear Layer (output classification)

        """
        super().__init__(n_images, 0, n_input_nodes)
        # Number of output classes
        self.n_weights_output = None
        self._n_weights_input = None
        self._n_output_nodes = output_nodes

        # Layer descriptor (used as a layer identifier)
        self._descriptor = descriptor

        # MLP structure
        # Input into MLP
        self._input_linear_layer = LinearLayer(n_images=self.n_images,
                                               n_input_nodes=n_input_nodes,
                                               n_output_nodes=mlp_nodes,
                                               descriptor=self._descriptor+'_ll_1')

        # Add the GeLu activation layer as a vectorized component
        self._vectorized_gelu_activation = np.vectorize(Activation.gelu_function)
        # Add the gradient of GeLu activation as a vectorized gradient term
        self._vectorized_gelu_grad = np.vectorize(Activation.grad_gelu)

        # Place the final output layer of the head
        self._output_linear_layer = LinearLayer(n_images=self.n_images,
                                                n_input_nodes=mlp_nodes,
                                                n_output_nodes=self._n_output_nodes,
                                                descriptor=self._descriptor+'_ll_2')

        # GeLu activation
        self._gelu_act = []

        # Store the input activations for backward pass
        self._input_activations = None

    def __str__(self):
        return print(f'MLP Layer: {self._descriptor}')

    def forward_prop(self, theta_values: np.ndarray, prior_layer_activations: np.ndarray):
        self.__str__()

        # Reset GeLU array
        self._gelu_act = []

        # Unpack weights
        input_linear_weights, output_linear_weights = self.unpack_weights(theta_values)

        # Store input activations for the backward pass
        self._input_activations = prior_layer_activations

        ''' Layer 1 '''
        # Feed the data through the mlp_head
        output_lin_layer_1 = self._input_linear_layer.forward_prop(input_linear_weights,
                                                                   prior_layer_activations)

        # Store the pre-activation values for GeLU's derivative
        self._output_linear_layer_1 = output_lin_layer_1

        ''' Layer 2 '''
        # Run the output through the GeLu activation layer
        for i in range(self.n_images):
            self._gelu_act.append(self._vectorized_gelu_activation(output_lin_layer_1[i]))

        ''' Layer 3  '''
        # Feed the resulting data through the final linear layer
        output_lin_layer_2 = self._output_linear_layer.forward_prop(output_linear_weights,
                                                                    np.asarray(self._gelu_act))

        return output_lin_layer_2

    def backprop(self, theta_values: np.ndarray, prior_layer_loss: np.ndarray):
        # Unpack the weights
        input_linear_weights, output_linear_weights = self.unpack_weights(theta_values)

        # MLP linear output layer error
        delta_1 = self._output_linear_layer.backprop(theta_values=output_linear_weights,
                                                     prior_layer_loss=prior_layer_loss)

        # GeLU gradient evaluated at the pre-activation values
        gelu_grad = self._vectorized_gelu_grad(self._output_linear_layer_1)

        # Calculate upstream loss
        upstream_loss = np.multiply(gelu_grad, self._output_linear_layer.dgrads_wrt_activations)

        # MLP linear input layer error
        delta_2 = self._input_linear_layer.backprop(theta_values=input_linear_weights,
                                                    prior_layer_loss=upstream_loss)

        # Flatten the gradients
        d_grad1 = delta_1.flatten('F')
        d_grad2 = delta_2.flatten('F')
        # Correct order of concatenation for evaluation
        d_grads = np.concatenate((d_grad2, d_grad1), axis=0)

        # Gradient with respect to activations (for loss feed of previous layer outside the MLP)
        self.dgrads_wrt_activations = self._input_linear_layer.get_delta_wrt_activations

        # Return the gradients as a single vector
        return d_grads

    @property
    def initiate_theta_values(self):
        # Initiate the weights for each of the linear layers within the MLP
        input_linear_layer_weights, self._n_weights_input = self._input_linear_layer.initiate_theta_values
        output_linear_layer_weights, _ = self._output_linear_layer.initiate_theta_values

        # All MLP weights
        mlp_weights = np.concatenate((input_linear_layer_weights, output_linear_layer_weights))

        # Return weights and total count
        return mlp_weights

    def unpack_weights(self, theta_values: np.ndarray):
        """
            'theta_values' has two elements in its array: the weights and bias vector for each
            linear layer. We unpack the elements here, and then when the linear layers are instantiated,
            they will separate the weights from the bias terms.
        """
        # Weights are packed as two distinct elements in an array
        input_linear_weights, output_linear_weights = (theta_values[:self._n_weights_input],
                                                       theta_values[self._n_weights_input:])
        return input_linear_weights, output_linear_weights
