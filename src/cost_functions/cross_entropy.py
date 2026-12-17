"""
File: cross_entropy.py

Description: Implements categorical cross-entropy loss function.

Author: Jose Solomon, Francois Charette (miniautonomous@gmail.com)
"""
import math
import numpy as np

from cost_functions import CostFunction
from layers import AttentionLayer


class CrossEntropy(CostFunction):
    def __init__(self, n_samples: int, n_labels: int, ref_labels: np.ndarray):
        """
            Implements multi-class cross-entropy loss function

        Parameters
        ----------
        n_samples: (int) number of samples used to train the model
        n_labels: (int) number of possible class labels
        ref_labels: (List) ground truth labels for the model
        """
        super().__init__(n_samples, n_labels, ref_labels)
        # Get the softmax function from the attention layer
        self._softmax = AttentionLayer.calculate_softmax

    def evaluate_loss_function(self, output: np.ndarray):
        # Evaluate cost function
        j_cost = 0.0
        for i in range(self.n_samples):
            # Evaluate the softmax across the array
            softmax_output = self._softmax(output[i])
            for j in range(self.n_labels):
                j_cost += (-self.y[i, j] * math.log(softmax_output[j]))
            if self._verbose:
                print(f'Function cost function: {j_cost}')
        return j_cost

    def loss_derivative(self, output: np.ndarray):
        # Derivative of the loss function
        loss_delta = []
        for i in range(self.n_samples):
            # Allocate the delta with respect to the activation output
            d_loss = np.zeros(shape=self.n_labels)
            # Evaluate the softmax across the array
            softmax_output = self._softmax(output[i])
            for j in range(self.n_labels):
                d_loss[j] = np.multiply(self.y[i, j], (softmax_output[j])-1)
            loss_delta.append(d_loss)
        if self._verbose:
            print(f'Function cost function: {np.asarray(loss_delta)}')
        return np.asarray(loss_delta)
