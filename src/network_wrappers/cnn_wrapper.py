# cnn_wrapper.py
#
# Description: Wraps the layers and hidden layers into
# a format that is compatible with the 'fmin_cg' function 
# from the 'scipy' package.
#
# Author: Jose Solomon (miniautonomous@gmail.com)

# Standard imports
import numpy as np

# Local imports
from layers import ConvLayer, HiddenLayer
from cost_functions import CostFunction, BinaryCrossEntropy


class CnnWrapper:
	def __init__(self, conv_layer: ConvLayer, hidden_layer: HiddenLayer, cost_function: CostFunction):
		self.conv_layer = conv_layer
		self.hidden_layer = hidden_layer
		# Create a placeholder for layers output
		self.cv_output = []
		self._cost_function = cost_function

	# Run forward prop
	def forward_prop(self, weights: list):
		# layers layer forward prop
		self.cv_output = self.conv_layer.forward_prop(weights)

		# FC layer forward prop
		return self.hidden_layer.forward_prop(weights, self.cv_output[0])

	# Run back prop
	def backprop(self, weights: np.ndarray):
		return self.hidden_layer.backprop(weights, self.cv_output[1])

	# Run forward prop
	def evaluate_cf(self, weights: np.ndarray):
		network_output = self.forward_prop(weights)
		return self._cost_function.evaluate_loss_function(network_output)

	# Run classifier
	def run_classifier(self, weights):
		# Go through forward
		cnn_output = self.forward_prop(weights)
		# Extract labels
		labels = np.argmax(cnn_output, axis=1)
		return labels
