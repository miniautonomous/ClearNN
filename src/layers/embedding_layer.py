# embedding_layer.py
#
# Description: Implements the embedding layer of the ViT to go from raw image
#              to input into the encoder block of the network.
#
# Author: Jose Solomon (miniautonomous@gmail.com)
# Standard imports
import numpy as np

# Local imports
from layers import BaseLayer, AttentionLayer

# Do you want to see the image?
VISUALIZE = False


class EmbeddingLayer(BaseLayer):
    def __init__(self,
                 n_images: int,
                 n_patches: int,
                 patch_size: int,
                 embedding_output_size: int,
                 descriptor: str):
        super().__init__(n_images, 0, 0)
        # Number of crops per image
        self._n_patches = n_patches

        # Size of each raw image patch
        self._patch_size = patch_size

        # Save the output dimension of the embedding
        self._embedding_output_size = embedding_output_size

        # Layer descriptor (used as a layer identifier)
        self._descriptor = descriptor

        # Size of the embedding weights
        self._n_embedding_weights = None

        # Size of the positional embeddings
        self._size_positional_embeddings = None

        # Forward activations to be stored for back prop
        self._image_patches = None

    def forward_prop(self, theta_values: np.ndarray, prior_layer_activations: np.ndarray):
        # State descriptor
        self.__str__()

        # Prepare the images for the embedding linear layer and store for backprop
        self._image_patches = prior_layer_activations

        # Unpack weights
        embedding_matrix = self.unpack_weights(theta_values)

        ''' Process the embedding patches '''
        full_encoding = []
        for i in range(self.n_images):
            # Linear transform the patches
            embedded_patches = np.matmul(self._image_patches[i], embedding_matrix)
            full_encoding.append(np.asarray(embedded_patches))
        return np.asarray(full_encoding)

    def backprop(self, theta_values: np.ndarray, prior_layer_loss: np.ndarray):
        # Accumulate errors with respect to the embedding matrix and position embeddings,
        # as well as the cls_tokens
        d0 = 0.0
        """
            Note: We are at the entry of the network, so there is no derivative wrt 
            activations that needs to be passed to the entry of the network
        """
        for i in range(self.n_images):
            # Derivative wrt to position embeddings for each patch
            emb_matrix_delta = np.matmul(np.transpose(self._image_patches[i]), prior_layer_loss[i])
            ''' Accumulate errors '''
            d0 = d0 + emb_matrix_delta
        # Scale results
        d_grad_wrt_emb_matrix = np.multiply(1 / self.n_images, d0)

        # Flatten gradients
        d_grads = d_grad_wrt_emb_matrix.flatten('F')
        return d_grads

    def __str__(self):
        return print(f"Embedding Layer: {self._descriptor}")

    @property
    def initiate_theta_values(self):
        """
            Import Details:
                The ViT embedding layer has three distinct components that need to be trained:
                1) Embedding matrix: a matrix that is trainable and linearly converts the raw image patches to
                                     a vector space of dimension of embedding_output_size.
                2) Position embedding: unique vectors whose values are updated during model training and
                                       that correlate the original position of the image patch with  all
                                       other image patches being fed to the ViT.
                3) CLS token: this is a unique vector that is arbitrarily initiated that represents what
                              type of class the original represents. It is updated during model training
                              as well and allows the ViT to learn the class of the given object.

        """
        # Embedding matrix
        """
            This matrix is trainable and will take the image patches and translate them to a vector space
        """
        embedding_matrix = np.random.uniform(low=-50.0,
                                             high=50.0,
                                             size=(self._patch_size, self._embedding_output_size))

        # Flatten the matrix
        embedding_matrix = embedding_matrix.flatten('F')
        self._n_embedding_weights = len(embedding_matrix)

        # In other versions of the code base, this is combined with CLS and position embeddings
        embedding_layer_weights = embedding_matrix

        # Return the weights and the total count
        return embedding_layer_weights

    def unpack_weights(self, theta_values: np.ndarray):
        """
            We have three elements to unpack here:
                1) The embedding matrix
                2) The positional embeddings
                3) The [CLS] token
        """
        # In current implementation, we only have the embedding matrix
        embedding_matrix = theta_values

        # Reshape the embedding matrix
        embedding_matrix = embedding_matrix.reshape(self._patch_size,
                                                    self._embedding_output_size,
                                                    order='F')
        return embedding_matrix
