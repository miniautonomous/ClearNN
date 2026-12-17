"""
File: binary_cross_entropy.py

Description: Implements the binary cross-entropy loss function.

Author: Jose Solomon, Francois Charette (miniautonomous@gmail.com)
"""
import math
import numpy as np

from cost_functions import CostFunction
from activation_functions import Activation


class BinaryCrossEntropy(CostFunction):
    def __init__(self, n_samples: int, n_labels: int, ref_labels):
        """
            Implements the binary cross-entropy loss function

        Parameters
        ----------
        n_samples: (int) number of samples used to train the model
        n_labels: (int) number of possible class labels
        ref_labels: (List) ground truth labels for the model
        """
        super().__init__(n_samples, n_labels, ref_labels)

        # Vectorized sigmoid activation function
        self._sigmoid_function = np.vectorize(Activation.sigmoid_function)

        # Create a vectorized implementation of its derivative
        self._grad_sigmoid_activation = np.vectorize(Activation.grad_sigmoid)

        # Epsilon value
        self._epsilon = 10 ** (-7)

    def evaluate_loss_function(self, output: np.ndarray):
        j_cost = 0.0
        print(f'Final network output: {output}')
        for i in range(0, self.n_samples):
            # output = self._sigmoid_function(output)
            for j in range(0, self.n_labels):
                j_cost += (-self.y[i, j] * math.log(output[i, j]) -
                           (1 - self.y[i, j]) * math.log(1 - output[i, j] +
                                                         self._epsilon))
        if self._verbose:
            print(f'Function cost function: {j_cost}')
        return j_cost / self.n_samples

    def loss_derivative(self, output: np.ndarray):
        # Derivative of the loss function
        loss_delta = []
        for i in range(self.n_samples):
            # Allocate the delta wrt the activation output
            loss_delta.append((output[i, :] - self.y[i, :]))
        if self._verbose:
            print(f'Gradient: {np.asarray(loss_delta)}')
        return np.asarray(loss_delta)
