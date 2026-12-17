"""
File: cost_function.py

Description: Parent class for the loss functions.

Author: Jose Solomon, Francois Charette (miniautonomous@gmail.com)
"""
import numpy as np


class CostFunction:
	# Initiate weights and input
	def __init__(self, n_samples: int,
				 n_labels: int,
				 ref_labels: list,
				 verbose: bool = False):
		self.n_samples = n_samples
		self.n_labels = n_labels
		self.y = ref_labels
		self._verbose = verbose

	def evaluate_loss_function(self, output: np.ndarray):
		print("This is a virtual method at the parent level; must be "
			  "implemented at the child level")
		raise NotImplementedError()

	def loss_derivative(self, output: np.ndarray):
		print("This is a virtual method at the parent level; must be "
			  "implemented at the child level")
		raise NotImplementedError()

