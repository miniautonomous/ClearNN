# conv_layer.py
#
# Description: Implements a layers layer within a CNN framework.
#
# Author: Jose Solomon (miniautonomous@gmail.com)

# Standard imports
import numpy as np

# Local imports
from layers import BaseLayer


class ConvLayer(BaseLayer):
    def __init__(self, n_images, n_kernels, n_input_nodes, image_dims, kernel_dims,
                 n_kernel_elements, size_pad, size_stride, input_data):
        super().__init__(n_images, n_kernels, n_input_nodes)

        # Layer pertinent parameters
        """
            Convention is as follows:
            image_dims[0] = # of pixels rows (height)
            image_dims[1] = # of pixels columns (width)
        """
        self.image_dims = image_dims
        ''' Convention is as follows:
            kernel_dims[0] = # of pixels rows (height)
            kernel_dims[1] = # of pixels columns (width)
            '''
        self.kernel_dims = kernel_dims

        # Total number of elements required for kernel definition
        self.n_kernel_elements = n_kernel_elements

        # Dimensions of the kernel application
        self.size_pad = size_pad
        self.size_stride = size_stride

        # Image data
        self.input_data = input_data

    # Forward propagation
    def forward_prop(self, theta_values, prior_layer_activations=None):
        # Kernel weights are first in the 1-D array
        k_theta_values = theta_values[0:self.n_kernel_elements:1]

        # Create square kernels
        kernels = self.create_kernels(k_theta_values)

        # Image output
        """
        Result of applying all prescribed filters to a given image. 
        i.e. if there are 5 kernels/filters, there will be 5 image
        convolutions to save per image 
        """
        image_output = []
        total_gradients = []

        # Process each image independently
        for i in range(0, self.n_images):
            # Create a square image
            image = np.reshape(self.input_data[0][i], (self.image_dims[0], self.image_dims[1]))

            # Filter output
            filter_output = []

            # Store gradients
            kernel_gradients = []

            # Gradient storage
            grad_output = []

            # Go through each of the kernels
            for j in range(0, self.n_kernels):
                # Process the image
                p_image = self.process_image(image, kernels[j])

                # Store output of layers
                filter_output.append(p_image[0])

                # Store the gradients for the given kernel
                kernel_gradients.append(p_image[1])

            # Save the output of each filter application
            image_output.append(np.asarray(filter_output).flatten())

            # Save the kernel gradients for the image
            grad_output.append(np.asarray(kernel_gradients))

            # Restructure the gradient into an array structure
            grad_array = grad_output[0][0]
            for k in range(1, self.n_kernels):
                grad_array = np.vstack((grad_array, grad_output[0][k]))

            # Sum the total arrays
            total_gradients.append(grad_array)

        # Return both layers and gradient terms
        return [np.asarray(image_output), total_gradients]

    # Process image - i.e. set up layers for one kernel
    def process_image(self, image, filter_values):
        # layers output
        image_conv = []

        # Gradient summation
        grad_sum = []

        # Start at the top left and move down to the bottom right
        for i in range(0, self.image_dims[0], self.size_stride):
            for j in range(0, self.image_dims[1], self.size_stride):
                # copy a box of the original image
                image_copy = image[i:i + self.kernel_dims[0], j:j + self.kernel_dims[1]]

                # Perform layers on the copy
                conv_output = self.perform_conv(image_copy, filter_values)

                # Add to the summation term
                image_conv.append(conv_output[0])

                # And then add to the gradient term
                grad_sum.append(conv_output[1].flatten('F'))

        return [image_conv, grad_sum]

    # Perform actual layers
    def perform_conv(self, image_copy, filter_values):
        image_conv = 0.0
        grad_sum_k = np.zeros((self.kernel_dims[0], self.kernel_dims[1]))

        # Perform layers
        for i in range(0, self.kernel_dims[0]):
            for j in range(0, self.kernel_dims[1]):
                image_conv = image_conv + float(image_copy[i, j] * filter_values[i, j])
                grad_sum_k[i, j] = image_copy[i, j]

        return [image_conv, grad_sum_k]

    # Create square kernels
    def create_kernels(self, theta_values):
        kernel_block = []

        # number of pixels in given filter
        n_pixels = self.kernel_dims[0] * self.kernel_dims[1]

        # Pixel counter
        pixel_increment = 0
        for i in range(0, self.n_kernels):
            filter_elements = theta_values[pixel_increment:pixel_increment + n_pixels:1]
            # Reshape pixels so they are in correct format
            kernel_block.append(filter_elements.reshape(self.kernel_dims[0], self.kernel_dims[1], order='F'))

            # increment the pixel counter
            pixel_increment = pixel_increment + n_pixels

        return kernel_block
