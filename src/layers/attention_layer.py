"""
File: attention_layer.py

Description: Implements an attention layer.

Author: José Solomon, François Charette (miniautonomous@gmail.com)
"""

# Standard imports
import numpy as np


# Local imports
from layers import BaseLayer


class AttentionLayer(BaseLayer):
    def __init__(self, n_images: int,
                 image_embedding_size: int,
                 qkv_dimension: int,
                 n_image_patches: int,
                 descriptor: str):
        """
            Implements the attention layer.

        Parameters
        ----------
        n_images: (int) number of images used for training
        image_embedding_size: (int) size of image splice once flattened
        qkv_dimension: (int) depth of the associated weight matrix
        descriptor: (str) layer string identifier
        """
        super().__init__(n_images, 0, qkv_dimension)

        # Layer descriptor (used as a layer identifier)
        self._descriptor = descriptor

        # Size of image splice
        self._image_embedding_size = image_embedding_size

        # Normalization constant
        self._dk = qkv_dimension

        # Number of patches per image (add [CLS] token)
        self._n_image_patches = n_image_patches

        # Store softmax value
        self._forward_softmax_value = []

        # Store attention
        self._forward_attention = []

        # Store forward activations
        self._forward_activations = []

        # Store QK' products
        self._forward_q_k_product = []

        # Store products
        self._v_product_matrix = None
        self._k_product_matrix = None
        self._q_product_matrix = None

        # Create new permutation matrices
        # Elementary matrix - E_rs (x) E_rs - required for W^v and W^Q calculation
        self._u_permutation_matrix = self.create_permutation_matrix(self._dk, False, False)

        # Elementary matrix - E_rs (x) E_rs' - required for W^k
        self._u_t_permutation_matrix = self.create_permutation_matrix(self._dk, False, True)

        # Non-square elementary matrices - E_rs (x) E_rs
        self._x_permutation_matrix = self.create_permutation_matrix_non_square(self._n_image_patches,
                                                                               self._dk,
                                                                               False, False)

        # Non-square elementary matrices - E_rs (x) E_rs'
        self._x_t_permutation_matrix = self.create_permutation_matrix_non_square(self._n_image_patches,
                                                                                 self._dk,
                                                                                 False, True)

        # Identity matrices
        # For weights and activations
        self._weights_eye_matrix = np.eye(self._dk)
        # For activations only
        self._x_eye_matrix = np.eye(self._n_image_patches)

        # Ones matrix
        self._ones_matrix = np.ones((self._n_image_patches, self._n_image_patches))

    def __str__(self):
        return print(f'Attention Layer: {self._descriptor}')

    def forward_prop(self, theta_values: np.ndarray, prior_layer_activations: np.ndarray):
        """
            Calculate the forward pass of attention.
        """
        # @Todo: add a logging option
        self.__str__()

        # Unpack weights
        query_weights, key_weights, value_weights = self.unpack_weights(theta_values)

        # Reset the attention array
        self._forward_attention = []

        ''' Process the input activations '''
        for i in range(self.n_images):
            # Store forward activations for backprop
            self._forward_activations.append(prior_layer_activations[i])

            # Query product
            self._q_product_matrix = np.matmul(prior_layer_activations[i], query_weights)
            # Key product
            self._k_product_matrix = np.matmul(prior_layer_activations[i], key_weights)
            # Value product
            self._v_product_matrix = np.matmul(prior_layer_activations[i], value_weights)

            # Calculate (& store) attention
            self._forward_attention.append(self.calculate_attention(self._q_product_matrix,
                                                                    self._k_product_matrix,
                                                                    self._v_product_matrix))
        # Convert the result as a numpy array
        return np.asarray(self._forward_attention)

    def backprop(self, theta_values: np.ndarray, prior_layer_loss: np.ndarray):
        # Unpack weights
        query_weights, key_weights, value_weights = self.unpack_weights(theta_values)

        # Accumulate errors with respect to weights
        d0 = 0.0
        d1 = 0.0
        d2 = 0.0
        # Accumulate error with respect to activations
        d3 = []

        for i in range(self.n_images):
            ''' Weights '''
            """
                Note that 'np.kron' is the Kronecker product.
            """
            # Delta with respect to value elements
            # W^v
            # Kron product with respect to the softmax value (Eq. 85 is implemented on lines 150, 153 & 156)
            v_kron_softmax = np.kron(self._weights_eye_matrix, self._forward_softmax_value[i])  #(Required expansion)

            # Kron product with respect to the weights (which is re-used for W_q expression)
            v_q_kron_weights = np.matmul(np.kron(self._weights_eye_matrix, self._forward_activations[i]),
                                         self._u_permutation_matrix)
            # W^v derivative
            w_v_delta = np.matmul(v_kron_softmax, v_q_kron_weights)

            # Kron product for other activations (used for W^k as well) 
            x_wv_kron = np.kron(self._weights_eye_matrix,
                                np.matmul(self._forward_activations[i], value_weights))

            # Kron product with respect to key values (Eq. 5.93 is implemented on lines 153, 163 & 167)
            x_wk_kron = np.kron(self._weights_eye_matrix,
                                np.transpose(np.matmul(self._forward_activations[i], key_weights)))

            # W^q derivative
            w_q_delta = np.divide(np.matmul(v_q_kron_weights, x_wk_kron), np.sqrt(self._dk))

            # Kron product for other weight values (Eq. 5.97 is implemented on lines 170, 173 and 176)
            x_wq_kron = np.kron(self._weights_eye_matrix,
                                np.matmul(self._forward_activations[i], query_weights))
            # Kron product with respect to the weights
            k_kron_weights = np.matmul(self._u_t_permutation_matrix,
                                       np.kron(self._weights_eye_matrix, np.transpose(self._forward_activations[i])))
            # W^k derivative
            w_k_delta = np.divide(np.matmul(x_wq_kron, k_kron_weights), np.sqrt(self._dk))

            ''' Activations '''
            ''' First Term: Please see derivations''' # (Eq. 5.102 is implemented from lines 180 to 192)
            first_term = np.matmul(self._x_permutation_matrix, np.kron(self._weights_eye_matrix, query_weights))
            second_term = np.kron(self._weights_eye_matrix,
                                  np.transpose(np.matmul(self._forward_activations[i], key_weights)))
            term_1 = np.matmul(first_term, second_term)

            ''' Second Term: Please see derivations'''
            third_term = np.kron(self._x_eye_matrix, np.matmul(self._forward_activations[i], query_weights))
            fourth_term = np.matmul(self._x_t_permutation_matrix, np.kron(np.transpose(key_weights),
                                                                          self._x_eye_matrix))
            term_2 = np.matmul(third_term, fourth_term)

            ''' Activation derivative '''
            activation_delta = np.divide(term_1 + term_2, np.sqrt(self._dk))

            ''' Softmax-dependent evaluations'''
            """
                Now we have to calculate the derivatives with respect to the row-wise softmax
                function.

                To do so, we will need to define some critical matrices, and then use the terms
                we derived to produced the correct gradient terms.
            """
            ''' Softmax Derivative Row-wise derivative terms '''
            # Normalized the raw values on a per row-basis
            value_adjusted = self._forward_q_k_product[i] - self._forward_q_k_product[i].max(axis=1, keepdims=True)
            # Element-wise application of the exponent function
            exp_matrix = np.exp(value_adjusted)
            # Summation across rows of the prior-matrix, giving the denominator of the softmax function
            softmax_denominator = np.matmul(exp_matrix, self._ones_matrix)
            # Row-wise softmax matrix
            softmax_matrix = np.divide(exp_matrix, softmax_denominator)
            # Double divide, (required for final delta term)
            double_divide_matrix = np.divide(softmax_matrix, softmax_denominator)

            # Derivatives with respect to the row-wise softmax function
            # W^Q
            w_q_delta = self._derivative_wrt_row_wise_softmax(w_q_delta,
                                                              softmax_matrix,
                                                              exp_matrix,
                                                              double_divide_matrix,
                                                              stride=self._n_image_patches)
            w_q_delta = np.matmul(w_q_delta, x_wv_kron)

            # W^K
            w_k_delta = self._derivative_wrt_row_wise_softmax(w_k_delta,
                                                              softmax_matrix,
                                                              exp_matrix,
                                                              double_divide_matrix,
                                                              stride=self._n_image_patches)
            w_k_delta = np.matmul(w_k_delta, x_wv_kron)

            # Activations
            activation_delta = self._derivative_wrt_row_wise_softmax(activation_delta,
                                                                     softmax_matrix,
                                                                     exp_matrix,
                                                                     double_divide_matrix,
                                                                     stride=self._n_image_patches)
            activation_delta = np.matmul(activation_delta, x_wv_kron)
            activation_delta += np.matmul(np.kron(self._x_eye_matrix, self._forward_softmax_value[i]),
                                          np.matmul(self._x_permutation_matrix,
                                                    np.kron(self._weights_eye_matrix, value_weights)))

            # Gradient breakdown section
            # W^V
            w_v_delta = self._matrix_split_and_product(w_v_delta,
                                                       prior_layer_loss[i],
                                                       vertical_split=self._dk,
                                                       horizontal_split=self._dk)

            # W^Q
            w_q_delta = self._matrix_split_and_product(w_q_delta,
                                                       prior_layer_loss[i],
                                                       vertical_split=self._dk,
                                                       horizontal_split=self._dk)

            # W^K
            w_k_delta = self._matrix_split_and_product(w_k_delta,
                                                       prior_layer_loss[i],
                                                       vertical_split=self._dk,
                                                       horizontal_split=self._dk)

            # Activations
            activation_delta = self._matrix_split_and_product(activation_delta,
                                                              prior_layer_loss[i],
                                                              vertical_split=self._n_image_patches,
                                                              horizontal_split=self._dk)

            # Query matrix error
            d0 = d0 + w_q_delta
            # Key matrix error
            d1 = d1 + w_k_delta
            # Value matrix error
            d2 = d2 + w_v_delta
            # Activation error
            d3.append(activation_delta)

        # We scale by number of instances
        d_grad0 = np.multiply(1/self.n_images, d0)
        d_grad1 = np.multiply(1/self.n_images, d1)
        d_grad2 = np.multiply(1/self.n_images, d2)

        """
            Store the deltas with respect to activations as a loss function for the
            prior layer in the network.
        """
        self.dgrads_wrt_activations = np.asarray(d3)

        # Flatten the gradients
        d_grad0 = d_grad0.flatten('F')
        d_grad1 = d_grad1.flatten('F')
        d_grad2 = d_grad2.flatten('F')
        d_grads = np.concatenate((d_grad0, d_grad1, d_grad2), axis=0)

        return d_grads

    def calculate_attention(self, q_matrix: np.ndarray, k_matrix: np.ndarray, v_matrix: np.ndarray):
        """
            Based on an extensive literature review, it is evident that the softmax function
            should be implemented on a row-wise basis.

        Parameters
        ----------
        q_matrix: Query tensor
        k_matrix: Key tensor
        v_matrix: Value tensor

        Returns
        -------
        Attention based on a row-wise application to the tensor
        """
        # Get the QK^T product, normalizing by d_k
        q_k_product = np.divide(np.matmul(q_matrix, np.transpose(k_matrix)), np.sqrt(self._dk))
        # Store for backprop purposes
        self._forward_q_k_product.append(q_k_product)
        # Calculate the softmax function on a row-wise basis
        row_wise_softmax = np.apply_along_axis(self.calculate_softmax, axis=1, arr=q_k_product)
        # Store for backprop purposes
        self._forward_softmax_value.append(row_wise_softmax)
        # Calculate attention based on this value (Yes! This is attention!)
        return np.matmul(row_wise_softmax, v_matrix)

    def calculate_jacobian(self):
        """
            This is a temporary function until I am sure I can
            create a more robust formulation.

        """
        # Vectorize the Softmax function
        vect_softmax = np.vectorize(self.calculate_softmax)
        # Create two base column vectors
        base_row_vector = vect_softmax(self._forward_activations)
        base_column_vector = np.zeros(self._forward_activations)

        # Create the base Jacobian (diagonal needs to be changed)
        base_jacobian = np.outer(np.multiply(-1, base_row_vector),
                                 base_column_vector)

        # Change the diagonals of said Jacobian
        ''' Softmax(x_i)*(1-Softmax(x_i))'''
        diagonal_terms = np.multiply(vect_softmax(np.diagonal(base_jacobian)),
                                     (1-vect_softmax(np.diagonal(base_jacobian))))
        # Replace the diagonal terms
        np.fill_diagonal(base_jacobian, diagonal_terms)

        return base_jacobian

    @property
    def initiate_theta_values(self):
        """
            Create the initial attention weights

        """
        # Initiate the Q, K, and V matrices
        query_weights = self.initiate_random_normalized_matrix(self._dk, self._image_embedding_size)
        key_weights = self.initiate_random_normalized_matrix(self._dk, self._image_embedding_size)
        value_weights = self.initiate_random_normalized_matrix(self._dk, self._image_embedding_size)

        # Flatten
        query_weights = query_weights.flatten('F')
        key_weights = key_weights.flatten('F')
        value_weights = value_weights.flatten('F')

        # Concatenate
        attention_weights = np.concatenate((query_weights, key_weights, value_weights), axis=0)

        # Return the weights and the total count
        return attention_weights

    def unpack_weights(self, theta_value: np.ndarray):
        # Reshape the weights to be in matrix form
        q, k, v = np.split(theta_value, indices_or_sections=3)

        # Reshape the matrices
        q = q.reshape(self._dk, self._image_embedding_size, order='F')
        k = k.reshape(self._dk, self._image_embedding_size, order='F')
        v = v.reshape(self._dk, self._image_embedding_size, order='F')
        return q, k, v

    @staticmethod
    def initiate_random_normalized_matrix(n_rows, n_cols):
        """
            Normalized each row of a matrix.
        """
        # Create a random matrix of given dimension
        # random_matrix = np.random.random((n_rows, n_cols))
        random_matrix = np.random.uniform(low=-10.0, high=10.0, size=(n_rows, n_cols))
        # Get the sum of each row
        sum_of_each_row = random_matrix.sum(axis=1, keepdims=True)

        # Resample any rows whose sum is too close to zero
        epsilon = 0.2
        small_rows = np.abs(sum_of_each_row)  < epsilon
        while small_rows.any():
            index = small_rows.flatten()
            random_matrix[index] = np.random.uniform(low=-10.0, high=10.0, size=(index.sum(), n_cols))
            sum_of_each_row[index] = random_matrix[index].sum(axis=1, keepdims=True)
            small_rows = np.abs(sum_of_each_row) < epsilon

        # Do an elementwise division of the sum to each row element
        return np.divide(random_matrix, sum_of_each_row)

    @staticmethod
    def calculate_softmax(x_base: np.ndarray):
        """
            Please note: the subtraction of the max element value is
            to ensure numerical stability.
        """
        # Epsilon safety value
        eps = 10**(-5)
        # Using an adjusted value across the array
        x_adjusted = x_base - np.max(x_base)
        return np.add(np.exp(x_adjusted)/np.sum(np.exp(x_adjusted)), eps)

    @staticmethod
    def create_permutation_matrix(dimension: int, transpose_m1: bool, transpose_m2: bool):
        """
            Efficient method to calculate a permutation matrix from elementary matrices.

        """
        # Create the permutation matrix lattice (full dimension)
        permutation_matrix = np.zeros((dimension**2, dimension**2))
        """
            There are two coordinate systems: one for moving around the matrix
            and one for placing the 1 within the matrix
        """
        matrix_coords = []
        within_matrix_coords = []
        # Move around in the permutation matrix
        for m_i in range(dimension):
            for m_j in range(dimension):
                matrix_x = m_i*dimension
                matrix_y = m_j*dimension
                if transpose_m1:
                    matrix_coords.append([matrix_y, matrix_x])
                else:
                    matrix_coords.append([matrix_x, matrix_y])
        # Move around within the matrix
        for i in range(dimension):
            for j in range(dimension):
                if transpose_m2:
                    within_matrix_coords.append([j, i])
                else:
                    within_matrix_coords.append([i, j])
        # Now do actual placement
        for k in range(dimension**2):
            x_coord = matrix_coords[k][0]+within_matrix_coords[k][0]
            y_coord = matrix_coords[k][1]+within_matrix_coords[k][1]
            permutation_matrix[x_coord, y_coord] = 1
        return permutation_matrix

    @staticmethod
    def create_permutation_matrix_non_square(dim_1: int, dim_2, transpose_m1: bool, transpose_m2: bool):
        """
            Efficient method to calculate a non-square permutation matrix from elementary matrices.
            Note: If you set dim_1 == dim_2, then you would get the square matrix implementation above,
            but for clarity of code, we do the square implementation separately since at first it may
            seem confusing to have two distinct dimensions and what the transpose actually produces.
        """
        # Create the permutation matrix lattice (full dimension)
        if transpose_m1 or transpose_m2:
            permutation_matrix = np.zeros((dim_1*dim_2, dim_1*dim_2))
        else:
            permutation_matrix = np.zeros((dim_1**2, dim_2**2))
        """                                                                                                           
            There are two coordinate systems: one for moving around the matrix
            and one for placing the 1 within the matrix
        """
        matrix_coords = []
        within_matrix_coords = []
        # Move around in the permutation matrix
        for m_i in range(dim_1):
            for m_j in range(dim_2):
                if transpose_m1:
                    matrix_x = m_j*dim_1
                    matrix_y = m_i*dim_2
                elif transpose_m2:
                    matrix_x = m_i*dim_2
                    matrix_y = m_j*dim_1
                else:
                    matrix_x = m_i*dim_1
                    matrix_y = m_j*dim_2
                matrix_coords.append([matrix_x, matrix_y])
        # Move around within the matrix
        for i in range(dim_1):
            for j in range(dim_2):
                if transpose_m2 and not transpose_m1:
                    within_matrix_coords.append([j, i])
                else:
                    within_matrix_coords.append([i, j])
        # Now do actual placement
        for k in range(dim_1*dim_2):
            x_coord = matrix_coords[k][0]+within_matrix_coords[k][0]
            y_coord = matrix_coords[k][1]+within_matrix_coords[k][1]
            permutation_matrix[x_coord, y_coord] = 1
        return permutation_matrix

    @staticmethod
    def create_permutation_matrix_brute_force(dimension: int, transpose_m1: bool, transpose_m2: bool):
        """
            Create a permutation matrix of the desired dimension and with the given
            transpose states.

            Please Note: This is the brute force implementation and should only use for smaller dimensions,
            i.e., dimensions < 28, given the expense for loop across Kronecker products. It was used
            to verify the results from the much more efficient methods implemented above.

        """
        # Create the elementary matrix
        permutation_matrix = np.zeros((dimension**2, dimension**2))
        for j in range(dimension):
            for k in range(dimension):
                # Zero out the matrices
                matrix_one = np.zeros((dimension, dimension))
                matrix_two = np.zeros((dimension, dimension))
                # Index the one value
                ''' Transpose the first matrix? '''
                if transpose_m1:
                    matrix_one[k, j] = 1
                else:
                    matrix_one[j, k] = 1
                ''' Transpose the second matrix? '''
                if transpose_m2:
                    matrix_two[k, j] = 1
                else:
                    matrix_two[j, k] = 1
                # Create the elementary matrix
                permutation_matrix = np.add(permutation_matrix, np.kron(matrix_one, matrix_two))
        return permutation_matrix

    @staticmethod
    def create_permutation_matrix_non_square_brute_force(dim_1: int, dim_2: int,
                                                         transpose_m1: bool, transpose_m2: bool):
        """
            Create a permutation matrix for non-square matrices

            Please Note: This is the brute force implementation and should only use for smaller dimensions,
            i.e., dimensions < 28, given the expense for loop across Kronecker products. It was used
            to verify the results from the much more efficient methods implemented above.

        """
        # Create the elementary matrix
        if transpose_m1 or transpose_m2:
            permutation_matrix = np.zeros((dim_1*dim_2, dim_1*dim_2))
        else:
            permutation_matrix = np.zeros((dim_1**2, dim_2**2))
        for j in range(dim_1):
            for k in range(dim_2):
                # Zero out the matrices
                matrix_one = np.zeros((dim_1, dim_2))
                matrix_two = np.zeros((dim_1, dim_2))
                # Index the one value
                matrix_one[j, k] = 1
                matrix_two[j, k] = 1
                # Create the elementary matrix
                if transpose_m1:
                    permutation_matrix = np.add(permutation_matrix, np.kron(np.transpose(matrix_one), matrix_two))
                elif transpose_m2:
                    permutation_matrix = np.add(permutation_matrix, np.kron(matrix_one, np.transpose(matrix_two)))
                else:
                    permutation_matrix = np.add(permutation_matrix, np.kron(matrix_one, matrix_two))
        return permutation_matrix

    def _derivative_wrt_row_wise_softmax(self, derivative_matrix: np.ndarray,
                                         softmax_matrix: np.ndarray,
                                         exp_matrix: np.ndarray,
                                         double_divide_matrix: np.ndarray,
                                         stride: int):
        delta_wrt_softmax = np.zeros(derivative_matrix.shape)
        for j in range(0, derivative_matrix.shape[0], stride):
            for k in range(0, derivative_matrix.shape[1], stride):
                delta_wrt_softmax[j:j + stride, k:k + stride] = \
                    np.multiply(softmax_matrix, derivative_matrix[j:j + stride, k:k + stride]) - \
                    np.multiply(np.matmul(np.multiply(exp_matrix, derivative_matrix[j:j + stride, k:k + stride]),
                                          self._ones_matrix), double_divide_matrix)
        return delta_wrt_softmax

    @staticmethod
    def _matrix_split_and_product(derivative_matrix: np.ndarray,
                                  prior_loss: np.ndarray,
                                  vertical_split: int,
                                  horizontal_split: int):
        # Split the array into small section as required
        split_derivative = [np.hsplit(segment, horizontal_split) for segment in
                            np.vsplit(derivative_matrix, vertical_split)]

        # Tabulate error
        weight_error_array = []

        # Go through each segment of the resulting split matrix
        for i in range(len(split_derivative)):
            weight_error_per_row = []
            for j in range(len(split_derivative[0])):
                per_weight_error = np.sum(np.multiply(prior_loss, split_derivative[i][j]))
                weight_error_per_row.append(per_weight_error)
            weight_error_array.append(weight_error_per_row)

        # Create the resulting error array
        return np.asarray(weight_error_array)
