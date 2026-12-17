# layer_normalization.py
#
# Description: Implements layer normalization as presented by Ci et al.
#
# Author: José Solomon, François Charette (miniautonomous@gmail.com)
# Standard imports
import math
import numpy as np

# Local imports
from layers import BaseLayer


class LayerNormalization(BaseLayer):
    def __init__(self,
                 n_images: int,
                 layer_dimension: int,
                 n_image_patches: int,
                 descriptor: str):
        super().__init__(n_images, 0, 0)
        # Save the vector space of the input activations
        self._layer_dimension = layer_dimension

        # Number of patches per image
        self._n_image_patches = n_image_patches

        # Layer descriptor
        self._descriptor = descriptor

        # Store the input activations for backprop
        self._input_activations = None

        # Length of a given gamma or beta array
        self._weight_len = None

        # Epsilon (used for numerics when there is low variance/STD
        self._epsilon = 10**-5

        """
            Values that will be stored from the forward pass that will
            be used in the backward pass
        """
        self._forward_mean = np.zeros(shape=(n_images, n_image_patches))
        self._forward_variance = np.zeros(shape=(n_images, n_image_patches))
        self._forward_std = np.zeros(shape=(n_images, n_image_patches))

        # Arrays that need to stored for backward pass
        self._normalized_activations = np.zeros(shape=(n_images, n_image_patches, layer_dimension))
        self.layer_norm = np.zeros(shape=(n_images, n_image_patches, layer_dimension))

        ''' Activation Jacobian  '''
        self._activation_jacobian = np.zeros((self._layer_dimension, self._layer_dimension))

    def __str__(self):
        return print(f'Normalization layer: {self._descriptor}')

    def forward_prop(self, theta_values: np.ndarray, prior_layer_activations: np.ndarray):
        """
            Implements layer normalization and stores values for backprop
        """
        # @Todo: Not sure yet if this will be a permanent feature, but here it is for now
        self.__str__()

        # Unpack the gamma (and later the beta values)
        gamma, beta = self.unpack_weights(theta_values)

        # Prepare the embeddings normalization and store for backprop
        self._input_activations = prior_layer_activations

        # Go through the images
        for i in range(self.n_images):
            # Scalar statistics per patch
            mean = []
            variance = []
            std = []
            # Arrays stored per patch
            normalized_activations = []
            forward_activations = []
            for j in range(self._n_image_patches):
                ''' Scalars '''
                # Calculate the mean
                mean.append(self.calculate_mean(prior_layer_activations[i, j]))
                # Calculate variance
                variance.append(self.calculate_variance(prior_layer_activations[i, j]))
                # Calculate the standard deviation
                std.append(np.sqrt(variance[-1]))

                ''' Arrays '''
                # Normalize the activations
                normalized_activations.append(np.asarray(np.divide(prior_layer_activations[i, j] - mean[-1],
                                                                   std[-1] + self._epsilon)))
                # Apply gain and then do a shift
                forward_activations.append(np.asarray(np.add(beta[j],
                                                             np.multiply(gamma[j], normalized_activations[-1]))))

            ''' Store scalars '''                                                                                       # noqa
            # Accumulate scalar statistics per image patch for backprop
            self._forward_mean[i, :] = mean
            self._forward_variance[i, :] = variance
            self._forward_std[i, :] = std

            ''' Store arrays '''
            self._normalized_activations[i, :, :] = np.asarray(normalized_activations)
            self.layer_norm[i, :, :] = np.asarray(forward_activations)

        # Return the normalized array
        return self.layer_norm

    def backprop(self, theta_values: np.ndarray, prior_layer_loss: np.ndarray):
        """
            Implements backpropagation for the linear layer.

        """
        # Unpack the gamma (and later beta) weights
        gamma, beta = self.unpack_weights(theta_values)

        # Accumulate errors wrt alpha & beta
        d0 = 0.0
        d1 = 0.0
        # Accumulate errors wrt to activations
        d2 = []

        for i in range(self.n_images):
            gamma_delta = []
            beta_delta = []
            per_image_act_derivative = []
            for j in range(self._n_image_patches):
                # Derivative wrt to weights
                gamma_delta.append(np.matmul(prior_layer_loss[i, j],
                                             np.diag(self._normalized_activations[i][j])))

                beta_delta.append(np.matmul(prior_layer_loss[i, j],
                                            np.identity(len(self.layer_norm[i][j]))))

                """ Activations """
                self.calculate_jacobian(input_activations=self._input_activations[i, j],
                                        std=self._forward_std[i][j],
                                        mean=self._forward_mean[i][j],
                                        variance=self._forward_variance[i][j])

                activation_error = np.matmul(np.multiply(gamma[j], prior_layer_loss[i, j]),
                                             self._activation_jacobian)
                # The mat-mult collapses an array, it is better to have it recovered
                per_image_act_derivative.append(activation_error)

            ''' Accumulate errors '''
            # Trainable parameters
            d0 += np.asarray(gamma_delta)
            d1 += np.asarray(beta_delta)

            # Activation error
            d2.append(per_image_act_derivative)

        # Scale the errors
        d_grad0 = np.multiply(1 / self.n_images, d0)
        d_grad1 = np.multiply(1 / self.n_images, d1)
        """
            Store the deltas wrt activations
        """
        self.dgrads_wrt_activations = np.asarray(d2)

        # Flatten the gradients
        d_grad0 = d_grad0.flatten('F')
        d_grad1 = d_grad1.flatten('F')
        d_grads = np.concatenate((d_grad0, d_grad1), axis=0)
        return d_grads

    def calculate_jacobian(self, input_activations: np.ndarray,
                           std: np.ndarray,
                           mean: np.ndarray,
                           variance: np.ndarray):
        """
            Calculate the Jacobian for the given image patch
        """
        for k in range(self._layer_dimension):
            for m in range(self._layer_dimension):
                if k == m:
                    first_term = np.multiply(std, (1 - (1 / self._layer_dimension)))
                else:
                    first_term = np.multiply(std, -1 / self._layer_dimension)

                # First term of the product expression
                p_1 = np.divide(input_activations[k] - mean, np.multiply(self._layer_dimension, std))
                # Second term of the product expression
                p_2 = input_activations[m] - mean
                second_term = np.multiply(p_1, p_2)
                # Final term for the Jacobian
                self._activation_jacobian[k, m] = np.divide(first_term - second_term, variance)

    @property
    def initiate_theta_values(self):
        # Gain
        gamma = np.ones((self._n_image_patches, self._layer_dimension))

        # Scale
        beta = np.zeros((self._n_image_patches, self._layer_dimension))

        # Flatten the weights to be scipy compliant
        gamma = gamma.flatten('F')
        beta = beta.flatten('F')

        # Store the length of each array for unpacking
        self._weight_len = len(gamma)

        # Return the weights as a concatenated object
        weights = np.concatenate((gamma, beta), axis=0)
        return weights

    def unpack_weights(self, theta_values: np.ndarray):
        # We have gamma and beta values, each of which is learnable
        gamma, beta = theta_values[:self._weight_len], theta_values[self._weight_len:]

        # Reshape the weights to be compliant with the add
        gamma = gamma.reshape(self._n_image_patches, self._layer_dimension, order='F')
        beta = beta.reshape(self._n_image_patches, self._layer_dimension, order='F')

        return gamma, beta

    @staticmethod
    def calculate_mean(x: np.ndarray):
        return np.mean(x)

    @staticmethod
    def calculate_variance(x: np.ndarray):
        return np.var(x)
    