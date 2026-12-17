"""
File:  hidden_layer.py

Description: Implements the fully connected layer with a CNN framework.

Author: Jose Solomon, Francois Charette (miniautonomous@gmail.com)
"""

# Standard imports
import numpy as np

# Local imports
from layers import BaseLayer


class HiddenLayer(BaseLayer):
    def __init__(self, n_images, n_kernels, n_input_nodes, n_nodes_per_kernel,
                 n_hidden_nodes, n_labels, act_function, n_kernel_elements, cost_function,
                 y_labels, x_data):
        super().__init__(n_images, n_kernels, n_input_nodes)

        # Layer pertinent parameters
        self.n_nodes_per_kernel = n_nodes_per_kernel
        self.n_hidden_nodes = n_hidden_nodes
        self.n_labels = n_labels
        self.act_function = act_function
        self.n_kernel_elements = n_kernel_elements
        self.cost_function = cost_function
        self.y_labels = y_labels
        self.x_data = x_data

        # Activations
        self.a1, self.a2, self.a3 = None, None, None

        # Sigmoid activation functions
        self.z, self.z1, self.z2 = None, None, None

    # Move from hidden to output
    def forward_prop(self, theta_values: np.ndarray, prior_layer_activations: np.ndarray):
        # Unpack weights and return
        theta_values = self.unpack_weights(theta_values)

        # Create a vectorized representation of the sigmoid function
        vect_sigmoid = np.vectorize(self.act_function.sigmoid_function)

        # Pass the convolutional layer outputs to the hidden layer
        conv_output = prior_layer_activations

        ''' Layer 1 '''
        # To keep bookkeeping clean, let's define variable z
        z = conv_output
        # Evaluate the activation function on the layers output
        a1 = vect_sigmoid(z)
        # Add the bias unit to the convOutput, which is our network input
        bias = np.ones([self.n_images, 1])
        # No activation option evaluation for output to layers
        # a1 = np.hstack((bias, z))
        a1 = np.hstack((bias, a1))
        # Take the product
        z1 = a1.dot(np.transpose(theta_values[0]))
        # Evaluate  activation function
        a2 = vect_sigmoid(z1)

        ''' Layer 2 '''
        # Add the bias unit
        a2 = np.hstack((bias, a2))
        # Take the product
        z2 = a2.dot(np.transpose(theta_values[1]))
        # Evaluate activation function
        a3 = vect_sigmoid(z2)

        # Store activation outputs
        self.a1 = a1
        self.a2 = a2
        self.a3 = a3

        # Store sigmoid inputs
        self.z = z
        self.z1 = z1
        self.z2 = z2

        return a3

    # Evaluate gradient with respect to weights
    def backprop(self, theta_values: np.ndarray, prior_layer_loss: np.ndarray):
        # Un-pack weights
        theta_values = self.unpack_weights(theta_values)

        # Vectorized version of the sigmoid function
        vect_sigmoid = np.vectorize(self.act_function.sigmoid_function)
        vect_grad = np.vectorize(self.act_function.grad_sigmoid)

        # Accumulate errors
        d0 = 0.0
        d1 = 0.0
        d2 = 0.0

        ''' Main loop -- back prop '''
        for i in range(0, self.n_images):
            image_grads = prior_layer_loss[i]

            # Output layer error
            delta3 = self.a3[i, :] - self.y_labels[i]

            # Hidden layer to input layer errors
            delta2 = np.multiply(np.transpose(theta_values[1]).dot(np.transpose(delta3)),
                                 np.hstack((1, vect_grad(self.z1[i, :]))))

            # Input layer error
            # No activation option evaluation for output to layers
            # delta1 = np.transpose(theta_values[0]).dot(np.transpose(delta2[1::]))
            delta1 = np.multiply(np.transpose(theta_values[0]).dot(np.transpose(delta2[1::])),
                                 np.hstack((1, vect_grad(self.z[i, :]))))

            ''' Accumulate errors '''
            # Here we go
            k_error = self.per_kernel_error(delta1[1::], image_grads)
            d0 = d0 + k_error

            # Here we end
            # Hidden layer to input layer errors
            d1 = d1 + np.outer(delta2[1::], self.a1[i, :])
            # Output layer error
            d2 = d2 + np.outer(np.transpose(delta3), self.a2[i, :])

        # Remember to scale by number of samples
        d_grad0 = np.multiply(1 / self.n_images, d0)
        d_grad1 = np.multiply(1 / self.n_images, d1)
        d_grad2 = np.multiply(1 / self.n_images, d2)

        # Flatten gradients
        d_grad0 = d_grad0.flatten('F')
        d_grad1 = d_grad1.flatten('F')
        d_grad2 = d_grad2.flatten('F')
        d_grads = np.concatenate((d_grad0, d_grad1, d_grad2), axis=0)

        # Return gradient as a single vector
        return d_grads

    # Evaluate cost function
    def evaluate_cf(self, theta_values, conv_output):
        # Go through forward prop
        nn_output = self.forward_prop(theta_values, conv_output)

        ''' Evaluate cost function '''
        j_cost = self.cost_function.evaluate_loss_function(nn_output)

        return j_cost

    # Calculate error per kernel
    def per_kernel_error(self, d1, image_grads):
        d_start = 0
        d_end = self.n_nodes_per_kernel
        k_error_array = []
        for j in range(0, self.n_kernels):
            # Propagate errors
            k_error = np.dot(d1[d_start:d_end:1], image_grads[d_start:d_end, :])
            # Increment count
            d_start += self.n_nodes_per_kernel
            d_end += self.n_nodes_per_kernel
            # Increment the error
            k_error_array = np.hstack((k_error_array, k_error))

        return k_error_array

    # Un-pack weights
    def unpack_weights(self, theta_values: np.ndarray):
        # Get the weights for the FC network
        weights = theta_values[self.n_kernel_elements::]

        # Now let's get the CNN to FCNN weights
        n_nodes_first_layer = self.n_hidden_nodes * (self.n_input_nodes + 1)
        theta1 = weights[0:n_nodes_first_layer]  # noqa

        # Hidden to output weights
        theta2 = weights[n_nodes_first_layer::]

        # Reshape the weights
        theta1 = theta1.reshape(self.n_hidden_nodes, self.n_input_nodes + 1, order='F')
        theta2 = theta2.reshape(self.n_labels, self.n_hidden_nodes + 1, order='F')
        return [theta1, theta2]
