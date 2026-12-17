"""
File: activation_functions.py

Description: This module implements a variety of activation functions.

Author: Jose Solomon, Francois Charette (miniautonomous@gmail.com)
"""
import math
import numpy as np


class Activation:
	# Initiate to 'safe' values
	def __init__(self):
		self._epsilon = 1

	@staticmethod
	def sigmoid_function(x: float) -> float:
		return 1 / (1 + np.exp(-x))

	# Gradient of sigmoid function
	def grad_sigmoid(self, x: float) -> float:
		return self.sigmoid_function(x) * (1 - self.sigmoid_function(x))

	@staticmethod
	def relu_function(x: float) -> float:
		return max(0, x)

	@staticmethod
	def grad_relu(x:float) -> float:
		return 1 if x >= 0 else 0

	@staticmethod
	def tanh_function(x: float) -> float:
		return math.tanh(x)

	@staticmethod
	def soft_plus_function(x: float) -> float:
		return math.log(1+math.exp(x))

	@staticmethod
	def gelu_function(x: float) -> float:
		return x/2 * (1 + math.erf(x/math.sqrt(2)))

	@staticmethod
	def grad_gelu(x: float) -> float:
		"""
			Implements the following expression:

			(1/2)*(1 + math.erf(x/math.sqrt(2))) + \
				((x*math.sqrt(1/(2*math.pi))) * math.exp((-x**2)/2))

		"""
		# First term
		first_term = np.divide((1 + math.erf(x/math.sqrt(2))), 2)
		# Second term
		second_term = np.multiply(x, math.sqrt(1/(2*math.pi)))
		# Third term
		third_term = math.exp(np.divide(-x**2, 2))
		# Return the derivative
		return first_term + second_term * third_term

