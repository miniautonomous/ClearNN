"""
File: base_layer.py

Description: Parent class of the various child layer classes.

Author: Jose Solomon, Francois Charette (miniautonomous@gmail.com)
"""
import numpy as np


class BaseLayer:
    def __init__(self, n_images: int = 0,
                 n_kernels: int = 0,
                 n_input_nodes: int = 0):
        """
            Base layer class.

        Parameters
        ----------
        n_images: (int) number of images
        n_kernels: ((int) number of kernels being applied
        n_input_nodes: (int) number of input nodes defined for the given layer
        """
        self.n_images = n_images
        self.n_kernels = n_kernels
        self.n_input_nodes = n_input_nodes

        # Gradient with respect to activations, (for prior loss backprop)
        self.dgrads_wrt_activations = []

    def forward_prop(self, theta_values: np.ndarray,
                     prior_layer_activations: np.ndarray):
        print("This is a virtual method at the parent level;"
              " must be implemented at the child level")
        raise NotImplementedError()

    def backprop(self, theta_values: np.ndarray,
                 prior_layer_loss: np.ndarray):
        print("This is a virtual method at the parent level;"
              " must be implemented at the child level")
        raise NotImplementedError()

    @staticmethod
    def unpack_weights(theta_values: np.ndarray):
        print("This is a virtual method at the parent level;"
              " must be implemented at the child level")
        raise NotImplementedError()

    # Overloaded method to unpack weights with other class constraints
    def unpack_weights(self, theta_values: np.ndarray):
        print("This is a virtual method at the parent level;"
              " must be implemented at the child level")
        raise NotImplementedError()

    @property
    # "Getter" function to initiate the weights of the given layer
    def initiate_theta_values(self):
        print("This is a virtual method at the parent level;"
              " must be implemented at the child level")
        raise NotImplementedError()

    @property
    def get_delta_wrt_activations(self):
        return self.dgrads_wrt_activations
