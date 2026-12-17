# graph_traversal.py
#
# Description: Mechanisms to go forward and backward across a graph. Used
#              primarily to debug the data flow.
#
# Author: Jose Solomon (miniautonomous@gmail.com)

# Standard imports
import numpy as np

# Local imports
from graph import Node


def forward_pass(traversal_node: Node,
                 input_array: np.ndarray,
                 weights: np.ndarray,
                 weight_splits: list):
    """
        Function to traverse a network graph in the forward direction.

    """
    weight_counter = 0
    activation_output = input_array
    # Split the weights
    weights = np.split(weights, weight_splits)
    while traversal_node is not None:
        activation_output = traversal_node.layer.forward_prop(weights[weight_counter],
                                                              activation_output)
        weight_counter += 1
        # Move on to the next layer
        traversal_node = traversal_node.next
    return activation_output


def backward_pass(traversal_node: Node,
                  loss_delta: np.ndarray,
                  weights: np.ndarray,
                  weight_splits: list):
    """
        Calculate the gradient of the loss function and then traverse
        the network in a backward pass to determine the weight update
        values.
    """
    # Start the weight counter at the last entry (and increment back to 0)
    weight_counter = len(weight_splits)-1
    # Weight update values
    weight_update_values = []
    # Split the weights
    weights = np.split(weights, weight_splits)
    while traversal_node is not None:                                                                                   # noqa
        weight_delta = traversal_node.layer.backprop(weights[weight_counter],
                                                     loss_delta)
        # Concat the result to the total weight update delta
        weight_update_values = np.concatenate((weight_delta, weight_update_values), axis=0)
        # Decrement the counter
        weight_counter -= 1
        # Get the derivative of the loss wrt to activations from the prior layer
        loss_delta = traversal_node.layer.get_delta_wrt_activations
        # Move to the previous layer
        traversal_node = traversal_node.prev
    return weight_update_values
