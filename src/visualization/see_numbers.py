# seeNumbers.py 
#
# Description: Visualize numbers being loaded from the 
# MNIST dataset. (Zip code numbers)
#
# Author: Jose Solomon (miniautonomous@gmail.com)
import matplotlib
import matplotlib.pyplot as plt
import numpy as np


class SeeNumbers:
	def __init__(self, x, y):
		"""
			Initiate the class so it knows how big to create the
			visualization window

		"""
		self.x_dim = x
		self.y_dim = y

	# Show a single number you define on its own
	def show_single_number(self, nda_number: np.ndarray):
		fig = plt.figure(num=None, figsize=(4, 4))
		fig.suptitle('MNIST Number')
		ax = fig.add_subplot(1, 1, 1)
		ax.matshow(nda_number.reshape((self.x_dim, self.y_dim)), cmap=matplotlib.cm.binary)
		plt.show()

	# Show a specified number of numbers at a given time, (in rows of 10)
	def show_numbers(self, nda_numbers: np.ndarray, n_images: int):
		fig = plt.figure(num=None, figsize=(4, 4))
		fig.suptitle('MNIST Numbers')
		for i in range(1, n_images+1):
			ax = fig.add_subplot(10, 10, i)
			ax.set_axis_off()
			ax.matshow(nda_numbers[i - 1].reshape((self.x_dim, self.y_dim)), cmap=matplotlib.cm.binary)
		plt.show()


def image_patch_visualization(raw_data: list, image_patches: list, patch_size: int):
	# Load the visualizer for a single image of MNIST dimensions
	visualize_numbers = SeeNumbers(x=28, y=28)

	# Show a single image
	visualize_numbers.show_single_number(raw_data)

	''' See cropped numbers '''
	# Load the visualize
	visualize_cropped_numbers = SeeNumbers(patch_size, patch_size)

	# Show a 1x4 grid of numbers
	visualize_cropped_numbers.show_numbers(np.squeeze(image_patches), len(image_patches[0]))
