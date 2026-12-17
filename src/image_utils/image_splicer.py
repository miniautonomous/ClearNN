"""
image_splicer.py

Description: Prepares an image for feeding into the ViT encoder.

Author: Jose Solomon, Francois Charette (miniautonomous@gmail.com)
"""
import numpy as np


class ImageSplicer:
    def __init__(self, number_of_crops: int, size_of_crop: int = 4):
        """
            We are assuming a square input image tensor in this class.

        """
        # This is the number of pixels that will be cropped from the border of
        # the original image
        self.n_pixel_crops = size_of_crop
        # This is the number of slices in an axis direction
        self.n_slices = number_of_crops // 2
        # MNIST image dimension
        self._mnist_image_dim = 28
        # Single dimension axis
        self._x_y_base_dim = self._mnist_image_dim - (2 * self.n_pixel_crops)
        # Dimension of the splice
        self._splice_size = self._x_y_base_dim // self.n_slices

    def splice_image_array(self, raw_image_array: np.ndarray) -> np.ndarray:
        spliced_image_array = []
        for raw_image in raw_image_array:
            # Crop the image
            cropped_image = self._crop_image(
                raw_image.reshape(self._mnist_image_dim, self._mnist_image_dim))
            # Now splice it
            spliced_image_array.append(self._slice_image(cropped_image))
        return np.asarray(spliced_image_array)

    def _slice_image(self, base_image: np.ndarray) -> np.ndarray:
        """
            Slice an image into patches
        """
        # Splice array
        image_splice_array = []
        # Image crop
        image_crop = np.zeros((self._x_y_base_dim // 2,
                               self._x_y_base_dim // 2))
        for i in range(0, self._x_y_base_dim, self._splice_size):
            for j in range(0, self._x_y_base_dim, self._splice_size):
                image_crop[:, :] = base_image[i:i+self._splice_size,
                                                j:j+self._splice_size]
                # Flatten the image (we assume a square dimension)
                image_splice_array.append(image_crop.reshape(
                    self._splice_size**2).copy())
        # Please note, this is a single cropped image array,
        # NOT the ENTIRE set of raw images
        return np.asarray(image_splice_array)

    def _crop_image(self, image: np.ndarray) -> np.ndarray:
        """
            Crop an image given the number of pixel to remove
        """
        cropped_image = image[self.n_pixel_crops:-self.n_pixel_crops,
            self.n_pixel_crops:-self.n_pixel_crops]
        return cropped_image
