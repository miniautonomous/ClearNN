# vit_wrapper.py
#
# Description: Wraps the layers of the ViT network into a format
# that is compatible with the 'fmin_cg' function within the 'scipy'
# package.
#
# Author: Jose Solomon (miniautonomous@gmail.com)

# Standard imports
import numpy as np

# Local imports
from cost_functions import CostFunction
from graph import Node


class VitWrapper:
    def __init__(self, network_head_node: Node,
                 network_tail_node: Node,
                 input_data: np.ndarray,
                 cost_function: CostFunction,
                 weight_splits: list):
        # Points to the head node of the network graph
        self._network_head_node = network_head_node
        # Points to the tail node of the network graph
        self._network_tail_node = network_tail_node
        # This can be a single image or all the images in the training set
        self._input_data = input_data
        # The required cost function
        self._cost_function = cost_function
        # Array at which the 1D array must be split by
        self._weight_split_list = weight_splits

    def forward_prop(self, weights: np.ndarray):
        """
            Function to traverse a network graph in the forward direction.

        """
        weight_counter = 0
        # Use the input data as the first set of activation inputs
        activation_output = self._input_data
        # Start traversing the graph at the head
        traversal_node = self._network_head_node
        #   Split the weights
        weights = np.split(weights, self._weight_split_list)
        while traversal_node is not None:
            activation_output = traversal_node.layer.forward_prop(weights[weight_counter],
                                                                  activation_output)
            weight_counter += 1
            # Move on to the next layer
            traversal_node = traversal_node.next
        # Return the activation output
        return activation_output

    def backprop(self, weights: np.ndarray):
        """
            Calculate the gradient of the loss function and then traverse
            the network in a backward pass to determine the weight update
            values.
        """
        # Gradient of the loss function
        prior_loss = self._cost_function.loss_derivative(self.forward_prop(weights))
        # Start traversing the graph at the tail
        traversal_node = self._network_tail_node
        # Weight update values
        weight_update_values = []                                                                                       
        # Start the weight counter at the last entry (and increment back to 0)
        weight_counter = len(self._weight_split_list) - 1
        # Split the weights
        weights = np.split(weights, self._weight_split_list)
        while traversal_node is not None:                                                                               
            # Determine the backprop for the given layer
            weight_delta = traversal_node.layer.backprop(weights[weight_counter],
                                                         prior_loss)
            # Concat the result to the total weight update delta (an update value for each weight)
            weight_update_values = np.concatenate((weight_delta, weight_update_values), axis=0)
            # Decrement the counter
            weight_counter -= 1
            # Get the derivative of the loss wrt to activations from the prior layer
            prior_loss = traversal_node.layer.get_delta_wrt_activations
            # Move to the previous layer
            traversal_node = traversal_node.prev
        return weight_update_values

    def evaluate_cost_function(self, weights: np.ndarray):
        network_output = self.forward_prop(weights)
        return self._cost_function.evaluate_loss_function(network_output)

    # Run classifier
    def run_classifier(self, weights):
        # Go through forward
        cnn_output = self.forward_prop(weights)
        # Extract labels
        labels = np.argmax(cnn_output, axis=1)
        return labels
