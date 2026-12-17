"""
File: network_driver.py

Description: Performs as a basic test bed for running NN.

Run a layers model or a fully-connected model?
*. 'CNN' for layers neural network
*. 'ViT' for Visual Transformer network

Author: Jose Solomon, Francois Charette (miniautonomous@gmail.com)
"""

# Standard imports
import gzip
import json
import kagglehub
import numpy as np
import os
import pickle
from scipy import optimize
import shutil

# Import home-grown packages
from activation_functions import activation_functions
from cost_functions import BinaryCrossEntropy
from graph import DoublyLinkedList, forward_pass, backward_pass
from image_utils import ImageSplicer
from layers import AttentionLayer, ConvLayer, EmbeddingLayer, FullyConnectedLayer, HiddenLayer, \
    MlpLayer, LayerNormalization
from network_wrappers import CnnWrapper, VitWrapper
from visualization import SeeNumbers, image_patch_visualization



# Train and run a Visual Transformer model
def run_vit(visualize: bool, save_weights: bool, train_set_long: tuple):
    """
        The form of the following function could leverage the OOP paradigm much
        more heavily, but given that ultimately the code base will be inserted into
        a Jupyter notebook, we will follow a bit more of a functional approach.
    """

    """
        Create data pipeline   
    """
    # Train on the specified number of images
    n_images = 3
    # Set the required input data & labels
    raw_images = train_set_long[0][0:n_images]
    image_labels = train_set_long[1][0:n_images]
    train_set = (raw_images, image_labels)

    # Set the number of labels, (number of potential classes)
    n_labels = 10

    # Number of patches per image
    n_patches = 4

    # Patch size
    patch_size = 100

    # Embedding output size (to be experimented with)
    embedding_output_size = 80

    # Set a fixed seed to create a deterministic run
    np.random.seed(2)

    # Attention embedding output
    """
        Since we are using a single head, this will be equivalent to 
        the embedding output size. If you have multiple heads, this 
        becomes:
                embedding_output_size/n_{heads}

    """
    qkv_dimension = embedding_output_size

    # MLP hidden nodes -- based on single head constraint
    mlp_nodes = qkv_dimension

    # MLP output nodes
    mlp_output_nodes = 80

    # Splice the images into patches
    image_splicer = ImageSplicer(number_of_crops=n_patches, size_of_crop=4)
    patch_image_array = image_splicer.splice_image_array(raw_images)

    # Display the results if required
    if visualize:
        # Show the image patches
        image_patch_visualization(train_set[0], patch_image_array, patch_size=10)

    # An array that keeps tabs of the sizes of the weights for the distinct layers of the network
    w_sizes = []

    # Let's see what the training set consists of
    print('Number of sample image in the training set is {}'.format(n_images))
    print('Each image has {} pixels'.format(str(len(train_set[0][0]))))

    # Create classification label matrix
    y_labels = np.zeros([n_images, 10])
    class_list = list(range(10))
    for i in range(n_images):
        for j in range(10):
            y_labels[i, j] = (class_list[j] == train_set[1][i])

    """
        Define a cost function: cross-entropy
    """
    loss_function = BinaryCrossEntropy(n_samples=n_images, n_labels=n_labels, ref_labels=y_labels)
    """
        Define the network
    """
    network_graph = DoublyLinkedList()

    ''' Embedding Layer '''
    """
        The embedding layer splits the images into patches, passes those patches 
        through a linear layer to create a lower-level representation and then
        add a [CLS] token and position embedding.
        
        Note: the patch size is 14**2, since we are splitting the original into 4
              distinct patches.
    """
    embedding_layer = EmbeddingLayer(n_images=n_images,
                                     n_patches=n_patches,
                                     patch_size=patch_size,
                                     embedding_output_size=embedding_output_size,
                                     descriptor='_embedding_layer')
    network_graph.push_back(embedding_layer)
    # Initiate the weights of the given layer and append them to the total network weights
    initial_weights = embedding_layer.initiate_theta_values
    # Keep tabs of the sizes of distinct weights
    """
        Since the weights need to be flattened for scipy.cg_min,
         we keep track of the number of weights for each layer
    """
    w_sizes.append(initial_weights.shape[0])

    ''' ViT Encoder '''
    """
        Our ViT Encoder consists of the following layers:

        #1: Layer normalization (1)
        #2: Attention layer
        #3: Layer normalization (2)
        #4: MLP output layer
            (MLP Construct: a) Linear layer
                            b) GeLU activation
                            c) Linear layer )
    """
    # Layer normalization #1
    norm_encoder_1 = LayerNormalization(n_images=n_images,
                                        layer_dimension=embedding_output_size,
                                        n_image_patches=n_patches,
                                        descriptor='ViT_layer_norm_1')
    network_graph.push_back(norm_encoder_1)
    # Initiate the weights of the given layer
    new_layer_weights = norm_encoder_1.initiate_theta_values
    # Update weight array
    w_sizes.append(new_layer_weights.shape[0] + w_sizes[-1])
    # Append them to the network's initial weights
    initial_weights = np.concatenate((initial_weights, new_layer_weights))

    # Attention layer (yes THE ATTENTION layer!)
    layer_attention = AttentionLayer(n_images=n_images,
                                     image_embedding_size=embedding_output_size,
                                     qkv_dimension=qkv_dimension,
                                     n_image_patches=n_patches,
                                     descriptor='Vit_Attention')
    network_graph.push_back(layer_attention)
    # Initiate the weights of the given layer
    new_layer_weights = layer_attention.initiate_theta_values
    # Update weight array
    w_sizes.append(new_layer_weights.shape[0]+w_sizes[-1])
    # Append them to the network's initial weights
    initial_weights = np.concatenate((initial_weights, new_layer_weights))

    # Layer normalization #2
    norm_encoder_2 = LayerNormalization(n_images=n_images,
                                        layer_dimension=qkv_dimension,
                                        n_image_patches=n_patches,
                                        descriptor='ViT_layer_norm_2')
    network_graph.push_back(norm_encoder_2)
    # Initiate the weights of the given layer
    new_layer_weights = norm_encoder_2.initiate_theta_values
    # Update weight array
    w_sizes.append(new_layer_weights.shape[0]+w_sizes[-1])
    # Append them to the network's initial weights
    initial_weights = np.concatenate((initial_weights, new_layer_weights))

    # MLP of the ViT encoder
    mlp_encoder = MlpLayer(n_images=n_images,
                           n_input_nodes=qkv_dimension,
                           mlp_nodes=mlp_nodes,
                           output_nodes=mlp_output_nodes,
                           descriptor='ViT_MLP')
    network_graph.push_back(mlp_encoder)
    # Initiate the weights of the given layer
    new_layer_weights = mlp_encoder.initiate_theta_values
    # Update weight array
    w_sizes.append(new_layer_weights.shape[0] + w_sizes[-1])
    # Append them to the network's initial weights
    initial_weights = np.concatenate((initial_weights, new_layer_weights))

    ''' Fully-Connected Layer '''
    classification_layer = FullyConnectedLayer(n_images=n_images,
                                               n_input_nodes=int(n_patches * mlp_output_nodes),
                                               n_output_nodes=n_labels,
                                               n_hidden_nodes=int(n_patches * embedding_output_size),
                                               descriptor='_output')
    network_graph.push_back(classification_layer)
    # Initiate the weights of the given layer and append them to the total network weights
    new_layer_weights = classification_layer.initiate_theta_values
    # Keep tabs of the sizes of distinct weights
    w_sizes.append(new_layer_weights.shape[0]+w_sizes[-1])
    # w_sizes.append(new_layer_weights.shape[0])
    # Append them to the network's initial weights
    initial_weights = np.concatenate((initial_weights, new_layer_weights))
    # initial_weights = new_layer_weights
    ''' End of Network Definition '''
    # Print the total number of weights
    print(f'Total number of network weights: {len(initial_weights)}')

    ''' Forward Pass '''
    """
        We are going to do a single forward pass, followed by
        a single backward pass to debug the implementation.
    """
    final_output = np.asarray(forward_pass(traversal_node=network_graph.head,
                                           input_array=patch_image_array,
                                           weights=initial_weights,
                                           weight_splits=w_sizes))
    print('Done with forward pass')

    ''' Evaluate the cost function'''
    # Just testing: the cost function is done on the CLS token only, i.e. the first row.
    cost_function_loss = loss_function.evaluate_loss_function(final_output)
    print(f'Our first loss values: {cost_function_loss}')

    ''' Backward Pass'''
    # Delta at the loss
    loss_function_gradient = loss_function.loss_derivative(final_output)
    loss_gradient = backward_pass(traversal_node=network_graph.tail,
                                  loss_delta=loss_function_gradient,
                                  weights=initial_weights,
                                  weight_splits=w_sizes)
    print(f'Done with a first backward pass. Size of loss gradient: {loss_gradient.shape[0]}')
    """
        Network Solver
    """
    vit_nn = VitWrapper(network_head_node=network_graph.head,
                        network_tail_node=network_graph.tail,
                        input_data=patch_image_array,
                        cost_function=loss_function,
                        weight_splits=w_sizes)

    # Use the scipy package to minimize the cost function with respect to the
    # weights
    optimization_result = optimize.fmin_ncg(f=vit_nn.evaluate_cost_function,
                                            x0=initial_weights,
                                            fprime=vit_nn.backprop,
                                            avextol=5e-5,
                                            maxiter=25,
                                            disp=True)

    # The network is trained, so run the classifier
    vit_lables = vit_nn.run_classifier(optimization_result)
    print(vit_lables)

    # Determine the accuracy of the trained model
    acc = determine_acc(vit_lables, image_labels)
    print("Final accuracy of the trained ViT: " + str(acc) + "%")

    if save_weights:
        print("Saving the trained model.")
        # Weights are being saved to a file
        write_to_file(optimization_result)

# Run a layers neural network
def run_cnn(visualize: bool, save_weights: bool, train_set_long: tuple):
    # Construct actual training set
    # @Todo: We are going to have to create a random data set
    n_images = 10
    raw_image = train_set_long[0][0:n_images]
    image_labels = train_set_long[1][0:n_images]
    train_set = (raw_image, image_labels)
    
    # Set number of labels
    n_labels = 10

    # Set image dimensions
    image_dims = [28, 28]

    # Define the number of kernels
    n_kernels = 5

    # Define kernel dimensions (square only please!)
    kernel_dims = [7, 7]
    
    # Define stride of layers
    """
    For now, the stride is set to the dimension of the kernel
    """
    stride = kernel_dims[0]
    print()
    # Define padding (leave at zero for now)
    padding = 0
    print()

    # Number of hidden nodes (not including bias node)
    n_hidden_nodes = 25

    # Let's see what the 'train_set' consists of
    print('Number of sample images in debug set ' + str(n_images))                                                      # noqa
    print('Each image has ' + str(len(train_set[0][0])) + ' number of pixels')

    if visualize:
        # Load the visualizer
        visualize_numbers = SeeNumbers(28, 28)

        # Show a 10x10 grid of numbers
        visualize_numbers.show_numbers(train_set[0], n_images)

    # Activation function
    act_function = activation_functions.Activation()

    # Determine the total number of weights required for the hidden layer
    calc_out = calc_output_dims(n_kernels, image_dims, kernel_dims, padding, stride)

    # Number of input nodes
    n_input_nodes = int(calc_out[0])

    # Number of nodes per kernel
    n_nodes_per_kernel = int(calc_out[1])

    # Create initially random weights
    weight_initiation = create_kernels_and_weights(n_kernels, kernel_dims, n_input_nodes, n_hidden_nodes, n_labels)

    # Total number of elements required for image kernels
    n_kernel_elements = weight_initiation[0]

    # Total number of elements for fully-connected weights
    n_fully_con_elements = weight_initiation[1]

    # Actual weights
    weights = weight_initiation[2]

    # Create classification label matrix
    y_labels = np.zeros([n_images, 10])  # noqa
    class_list = list(range(0, 10))
    for i in range(0, n_images):
        for j in range(0, 10):
            y_labels[i, j] = (class_list[j] == train_set[1][i])

    # Cost function
    cost_function = BinaryCrossEntropy(n_samples=n_images, n_labels=10, ref_labels=y_labels)

    """
	Network Details: # noqa
		Input Layer: 1 layers layer with 5 kernels/filters
		pooling Layer: 1 max pooling layer operating over 2x2 grid
		Hidden layer: 1 fully connected output layer with 25 nodes (+1 bias node)
		Output layer: 10 nodes at the output layer

		Initiate the layers next
    """
    # layers layer
    cv_layer = ConvLayer(n_images, n_kernels, n_input_nodes, image_dims, kernel_dims,
                         n_kernel_elements, padding, stride, train_set)

    # Hidden FC network
    hidden_layer = HiddenLayer(n_images, n_kernels, n_input_nodes,
                               n_nodes_per_kernel, n_hidden_nodes,
                               n_labels, act_function, n_kernel_elements,
                               cost_function, y_labels, train_set)

    """
        Forward Prop
    """
    # Testing cv layer
    cv_output = cv_layer.forward_prop(weights)

    # Testing fully-connected layer
    output = hidden_layer.evaluate_cf(weights, cv_output[0])

    """
        Back Prop
    """
    grad_output = hidden_layer.backprop(weights, cv_output[1])

    # Initiate a wrapper
    conv_nn = CnnWrapper(cv_layer, hidden_layer, cost_function)
    # Set up the forward prop functions
    test = conv_nn.forward_prop(weights)
    test2 = conv_nn.backprop(weights)
    print(len(weights))
    # Do the minimization
    result = optimize.fmin_cg(conv_nn.evaluate_cf, weights, fprime=conv_nn.backprop)

    # Run the classifier
    cnn_labels = conv_nn.run_classifier(result)
    print(cnn_labels)

    # Determine accuracy
    acc = determine_acc(cnn_labels, image_labels)
    print("Final accuracy of the trained NN: " + str(acc) + "%")

    if save_weights:
        print("Saving trained model.")
        # Weights are being written to a file
        write_to_file(result)


# Create the kernels and weights for network
def create_kernels_and_weights(n_kernels, kernel_dims, n_input_nodes, n_hidden_nodes, n_labels):
    # Image layers kernels
    kernels = []
    for n in range(0, n_kernels):
        square_kernels = np.random.random((kernel_dims[0], kernel_dims[1]))
        kernels.append(square_kernels.flatten('F'))

    # Single stacked array
    single_array = np.concatenate(kernels, axis=0)

    # Determine the number of elements for layers
    n_kernel_elements = len(single_array)

    # Fully connected kernels
    random_range = 0.12
    theta1 = np.random.uniform(-random_range, random_range, size=(n_hidden_nodes, n_input_nodes + 1))
    theta2 = np.random.uniform(-random_range, random_range, size=(n_labels, n_hidden_nodes + 1))

    # Flatten initial weight values
    ''' Required to be compatible with cg minimization method '''
    theta1 = theta1.flatten('F')
    theta2 = theta2.flatten('F')

    # Concatenate all weights
    theta = np.concatenate((theta1, theta2), axis=0)

    # Determine the number of elements for the FC layer
    n_fully_con_elements = len(theta)

    # Combine both kernels and FC weights
    weights = np.concatenate((single_array, theta), axis=0)

    # Let's return the weights as separate entities
    return [n_kernel_elements, n_fully_con_elements, weights]


# Create random initial kernels and weights
def calc_output_dims(n_kernels, image_dims, kernel_dims, size_pad, size_stride):
    total_ouput = 0
    # Do counts per kernel
    for i in range(0, n_kernels):
        # Height
        out_height = 1 + ((image_dims[0] - kernel_dims[0] + 2 * size_pad) / size_stride)
        # Width
        out_width = 1 + ((image_dims[1] - kernel_dims[1] + 2 * size_pad) / size_stride)
        output_per_kernel = out_height * out_width
        # Tally results
        total_ouput += output_per_kernel

    # Return final element count
    return [total_ouput, output_per_kernel]


# Print Accuracy
def determine_acc(nn_labels, ref_labels):
    score = 0.0
    for i in range(0, len(nn_labels)):
        score = score + float(nn_labels[i] == ref_labels[i])

    # Return accuracy in terms of percentage
    return score / float(len(nn_labels)) * 100


# Write the weights to a file
def write_to_file(result):
    np.savetxt(f'TrainedWeights_{model}.txt', result, fmt='%f')


# We begin at the end
if __name__ == '__main__':
    # Read the desired config
    with open('config.json') as f:
        config = json.load(f)
    model = config["model"]
    visualize = config["visualize"]
    save_weights = config["save_weights"]

    # Let's import the mnist data if it is not loaded already
    try:
        if not os.path.exists('mnist.pkl.gz'):
            # Get the pickle file if it doesn't exist locally
            cached = kagglehub.dataset_download("pablotab/mnistpklgz", path="mnist.pkl.gz")
            target = os.path.join(os.getcwd(), 'mnist.pkl.gz')
            shutil.copy(cached, target)
            print('Loaded the digits')
    except Exception as e:  
        print(f"Error loading mnist data: {e}")
        exit(1)

    # Let's load the digits
    f = gzip.open('mnist.pkl.gz', 'rb')
    # Let's split things up into training and testing
    train_set_long, valid_set, test_set = pickle.load(f, encoding='latin1')

    if model == 'CNN':
        run_cnn(visualize, save_weights, train_set_long)
    else:
        run_vit(visualize, save_weights, train_set_long)
