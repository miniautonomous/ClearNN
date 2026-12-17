# ClearNN

This code implements the mathematical framework proposed in [*Deep Learning in the Visual Domain: Backpropagation in 
Theory, Code & Practice for Convolutional Networks and Vision Transformers*](https://www.wiley.com/en-us/shop/general-introductory-electrical-electronics-engineering/deep-learning-in-the-visual-domain-backpropagation-in-theory-code-and-practice-for-convolutional-networks-and-vision-transformers-p-9781394427918). The code's focus is on the forward and 
backward pass of information in a shallow Convolutional Neural Network (CNN), as well as that of a Vision
Transformer (ViT). It presents the implementation of both network topologies in *Python* as direct translations of the
mathematical formulations presented in the text.

The primary goal of the codebase is to be an educational framework by adding clarity and insight into how distinct layers 
are defined, how they function as operators, and finally, via backpropagation, how they learn. By cloning this 
repository, the reader will be able to experiment directly with the content discussed in Chapters 3, 4 and 5 of the 
book. 

The form of this experimentation can take many shapes. The *Jupyter* notebooks in `notebooks/` follow the
mathematical discourse of the book for the CNN (Chapter 3), while the Vision Transformer of Chapters 4 and 5 is
trained and run through
`network_driver.py` (see [Running the driver](#running-the-driver)). The library is also installable with *pip*, so
individual layers can be imported into a reader's own codebase and, paired with the right solver/optimizer, used there.

### Companion repository

The end-to-end autonomous driving GUI of Chapter 6, built on the CARLA simulator, lives in its own repository:
[e2e_driver](https://github.com/miniautonomous/e2e_driver).

___
## Table of Contents

- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Setting Up Virtual Environment](#setting-up-virtual-environment)
  - [Getting the Data](#getting-the-data)
- [Project Structure](#project-structure)
  - [Key Components](#key-components)
- [Running the driver](#running-the-driver)
- [Running Notebooks](#running-notebooks)
  - [Starting Jupyter Notebook](#starting-jupyter-notebook)
  - [Running Notebooks Programmatically](#running-notebooks-programmatically)
- [Development](#development)
  - [Installing Development Dependencies](#installing-development-dependencies)
  - [Running Tests](#running-tests)
  - [Code Checks](#code-checks)
- [A Note on the Code](#a-note-on-the-code)
- [Contributing](#contributing)
- [License](#license)
- [Authors](#authors)
___

## Getting Started

### Prerequisites

- Python >= 3.9
- Conda (recommended) or pip
- An internet connection the first time the driver runs (to download MNIST)

### Setting Up Virtual Environment

#### Using Conda (Recommended)

1. Create the conda environment from the `environment.yml` file:
   ```bash
   conda env create -f environment.yml
   ```

2. Activate the environment:
   ```bash
   conda activate clearnn
   ```

3. Install the package in editable mode (needed to import the layers in your own code and to run the tests):
   ```bash
   pip install -e .
   ```

#### Using pip/venv (Alternative)

1. Create a virtual environment:
   ```bash
   python -m venv venv
   ```

2. Activate the virtual environment:
   ```bash
   # On Linux/Mac:
   source venv/bin/activate
   
   # On Windows:
   venv\Scripts\activate
   ```

3. Install the package in editable mode:
   ```bash
   pip install -e .
   ```

To also run the tests, install the development extras instead: `pip install -e ".[dev]"` (the quotes are needed in
*zsh*, the default shell on macOS).

### Getting the Data

The examples train on [MNIST](https://en.wikipedia.org/wiki/MNIST_database) handwritten digits. There is nothing to
download by hand: the first time `network_driver.py` runs, it fetches the dataset through
[kagglehub](https://github.com/Kaggle/kagglehub) and saves it as `mnist.pkl.gz` (about 16 MB) in the project root.
Later runs reuse that file. It is listed in `.gitignore`, so it never ends up in a commit.

## Project Structure

```
ClearNN/
├── src/                          # Source code directory
│   ├── activation_functions/     # Activation function implementations
│   │   └── activation_functions.py
│   ├── cost_functions/           # Loss/cost function implementations
│   │   ├── binary_cross_entropy.py
│   │   ├── cross_entropy.py
│   │   └── cost_function.py
│   ├── graph/                    # Graph data structures and traversal
│   │   ├── doubly_linked_list.py
│   │   └── graph_traversal.py
│   ├── image_utils/              # Image processing utilities
│   │   └── image_splicer.py
│   ├── layers/                   # Neural network layer implementations
│   │   ├── attention_layer.py
│   │   ├── base_layer.py
│   │   ├── classification_layer.py
│   │   ├── conv_layer.py
│   │   ├── embedding_layer.py
│   │   ├── fully_connected_layer.py
│   │   ├── hidden_layer.py
│   │   ├── layer_normalization.py
│   │   ├── linear_layer.py
│   │   └── mlp_layer.py
│   ├── network_wrappers/         # High-level network wrappers
│   │   ├── cnn_wrapper.py
│   │   └── vit_wrapper.py
│   ├── visualization/            # Visualization utilities
│   │   └── see_numbers.py
│   └── network_driver.py         # Runs the CNN or ViT examples (see below)
├── notebooks/                    # Jupyter notebooks
│   └── CNN.ipynb                 # Convolutional Neural Network (Chapter 3)
├── tests/                        # pytest suite (gradient, shape and collapse checks)
├── config.json                   # Which model network_driver.py runs
├── environment.yml               # Conda environment configuration
├── pyproject.toml                # Project configuration and dependencies
├── setup.py                      # Legacy setuptools shim
├── CONTRIBUTING.md               # How to get involved
├── LICENSE                       # Apache License 2.0
└── README.md                     # This file
```

### Key Components

- **`layers/`**: Various layer types (convolutional, fully connected, attention, layer normalization, MLP, etc.)
- **`network_wrappers/`**: High-level wrappers that connect the CNN and ViT layers to *SciPy*'s optimizers
- **`activation_functions/`**: Activation functions (sigmoid, ReLU, GELU, etc.)
- **`cost_functions/`**: Loss functions (cross-entropy, binary cross-entropy)
- **`graph/`**: The doubly linked list that strings the ViT layers together for the forward and backward pass
- **`image_utils/`**: Splits images into the patches the ViT consumes
- **`visualization/`**: Tools for visualizing network outputs and data

## Running the driver

From the project root, run the driver with the options from `config.json`:

```bash
python src/network_driver.py
```

`config.json` (in the project root) must define:

| Key | Values |
|-----|--------|
| `model` | `"CNN"` or `"ViT"` |
| `visualize` | `true` / `false` |
| `save_weights` | `true` / `false` |

Example: `{"model":"ViT","visualize":false,"save_weights":false}`

**What to expect.** With the shipped settings (`"model": "ViT"`), the driver trains the Vision Transformer on the first
three MNIST digits and should classify them as `[5 0 4]`, i.e. 100%. It takes about 2 minutes on an M4 MacBook Air,
a few minutes more on slower laptops; the optimizer's iteration count can vary slightly from machine to machine.

To experiment, the main knobs are at the top of `run_vit()` in `src/network_driver.py`: `n_images` (how many digits
to train on), the random seed (`np.random.seed(2)`), and the optimizer's `maxiter`. Training time grows quickly with
`n_images`.

## Running Notebooks

### Starting Jupyter Notebook

1. Make sure your virtual environment is activated:
   ```bash
   conda activate clearnn  # or activate your venv
   ```

2. Navigate to the project root directory:
   ```bash
   cd /path/to/ClearNN
   ```

3. Start Jupyter Notebook:
   ```bash
   jupyter notebook
   ```

   Or if you prefer JupyterLab:
   ```bash
   jupyter lab
   ```

4. Open the desired notebook from the `notebooks/` directory:
   - `CNN.ipynb` - Convolutional neural network, following Chapter 3

### Running Notebooks Programmatically

You can also run notebooks from the command line using `nbconvert`:

```bash
jupyter nbconvert --to notebook --execute notebooks/CNN.ipynb --output executed_CNN.ipynb
```

## Development

### Installing Development Dependencies

To install development dependencies (testing, linting, etc.):

```bash
pip install -e ".[dev]"
```

### Running Tests

From the project root:

```bash
pytest
```

The suite (66 tests, a couple of seconds, no data download) checks every CNN and ViT layer's backward pass against
finite differences, the shape of every layer's input, output and gradients, and that the ViT does not start training
in a "collapsed" state where it ignores its input. On macOS you may see `RuntimeWarning: ... encountered in matmul`
lines; they are false alarms from Apple's Accelerate library on perfectly finite numbers and do not affect results.

### Code Checks

The tests are kept clean under `flake8` and `mypy`:

```bash
flake8 --max-line-length 100 tests
mypy --ignore-missing-imports tests
```

## A Note on the Code

The code favors a one-to-one match with the book's equations over speed or brevity, so expect explicit loops where a
production library would vectorize. One known gap between documentation and code: the `EmbeddingLayer` docstring
describes a [CLS] token and positional embeddings, but the layer implements only the embedding matrix. This does not
affect the gradients or the results above.

## Contributing

Fork it, experiment with it, extend it -- that's exactly the intent of this repository. For questions, ideas, or to show
off what you built with it, reach out on [Discord](https://discord.gg/Drd7QbfzTE) to share with the community, or reach
out to us authors at [email](mailto:miniautonomous@gmail.com). PRs are accepted here once we have enough time to review
(nothing merges to `main` without a review from José or François), though forking and reaching out is our preferred
way for people to engage. See [CONTRIBUTING.md](CONTRIBUTING.md) for more.

## License

Apache License 2.0 -- see the [LICENSE](LICENSE) file for details.

## Authors

- José Solomon
- François Charette

Contact: miniautonomous@gmail.com
