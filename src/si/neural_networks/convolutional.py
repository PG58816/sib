import copy
from typing import Tuple, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from si.neural_networks.layers import Layer
from si.neural_networks.optimizers import Optimizer

def compute_padding(input_size: int, kernel_size: int, stride: int, padding: Union[str, int]) -> Tuple[int, int]:
    """
    Compute how many zeros to add before and after one spatial dimension.

    Parameters
    ----------
    input_size: int
        The height or the width of the input.
    kernel_size: int
        The size of the kernel (or pooling window).
    stride: int
        The step between two windows.
    padding: str or int
        'valid' (no padding), 'same' (output size = ceil(input_size / stride)) or an integer.

    Returns
    -------
    Tuple[int, int]
        The number of zeros before and after.
    """
    if padding == 'valid':
        return 0, 0
    if padding == 'same':
        output_size = int(np.ceil(input_size / stride))
        total = max((output_size - 1) * stride + kernel_size - input_size, 0)
        return total // 2, total - total // 2
    if isinstance(padding, int) and padding >= 0:
        return padding, padding
    raise ValueError("padding must be 'valid', 'same' or a non-negative integer")


def output_size(input_size: int, kernel_size: int, stride: int, pad: Tuple[int, int]) -> int:
    """Number of window positions along one dimension: (n + p_before + p_after - k) // s + 1."""
    return (input_size + pad[0] + pad[1] - kernel_size) // stride + 1


def extract_patches(X: np.ndarray, kernel_size: int, stride: int) -> np.ndarray:
    """
    Extract all the (kernel_size x kernel_size) windows of a batch of images.

    Parameters
    ----------
    X: numpy.ndarray
        Input of shape (n_examples, height, width, channels), already padded.

    Returns
    -------
    numpy.ndarray
        Patches of shape (n_examples, out_height, out_width, kernel_size, kernel_size, channels).
        This is a view: no data is copied.
    """

    windows = sliding_window_view(X, (kernel_size, kernel_size), axis=(1, 2))
    windows = windows[:, ::stride, ::stride]
    return windows.transpose(0, 1, 2, 4, 5, 3)


class Conv2D(Layer):
    """
    2D convolutional layer. Inputs and outputs are 4D tensors (n_examples, height, width, channels).
    """

    def __init__(self, n_filters: int, kernel_size: int = 3, stride: int = 1,
                 padding: Union[str, int] = 'valid', input_shape: tuple = None):
        """
        Initialize the convolutional layer.

        Parameters
        ----------
        n_filters: int
            The number of filters (kernels) = depth of the output.
        kernel_size: int
            The height and width of each kernel.
        stride: int
            The step between two consecutive windows.
        padding: str or int
            'valid', 'same' or the number of zeros to add on each side.
        input_shape: tuple
            The shape of one example (height, width, channels). Only needed for the first layer.
        """
        super().__init__()
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self._input_shape = input_shape

        self.weights = None  
        self.biases = None  
        self.w_opt = None
        self.b_opt = None

        self.input = None
        self.patches = None

    def _paddings(self):
        """Return the padding of the height and of the width: ((before, after), (before, after))."""
        h, w, _ = self.input_shape()
        pad_h = compute_padding(h, self.kernel_size, self.stride, self.padding)
        pad_w = compute_padding(w, self.kernel_size, self.stride, self.padding)
        return pad_h, pad_w

    def initialize(self, optimizer: Optimizer = None) -> 'Conv2D':
        """
        Initialize the kernels and the biases.

        Algorithm
        ---------
        1. in_channels is the last dimension of the input shape;
        2. weights: np.random.randn(k, k, in_channels, n_filters) * sqrt(2 / (k * k * in_channels))  (He initialization);
        3. biases: zeros with shape (1, n_filters);
        4. w_opt and b_opt: one deep copy of the optimizer each.

        Returns
        -------
        Conv2D
            The layer itself.
        """
        k = self.kernel_size
        in_channels = self.input_shape()[-1]

        self.weights = np.random.randn(k, k, in_channels, self.n_filters) * np.sqrt(2 / (k * k * in_channels))
        self.biases = np.zeros((1, self.n_filters))

        if optimizer is not None:
            self.w_opt = copy.deepcopy(optimizer)
            self.b_opt = copy.deepcopy(optimizer)

        return self

    def parameters(self) -> int:
        """Number of learnable parameters (weights + biases)."""
        return int(np.prod(self.weights.shape) + np.prod(self.biases.shape))

    def output_shape(self) -> tuple:
        """
        Shape of the output of one example: (out_height, out_width, n_filters).
        Hint: use self._paddings() and output_size().
        """
        h, w, _ = self.input_shape()
        pad_h, pad_w = self._paddings()
        out_h = output_size(h, self.kernel_size, self.stride, pad_h)
        out_w = output_size(w, self.kernel_size, self.stride, pad_w)
        return (out_h, out_w, self.n_filters)

    def forward_propagation(self, input: np.ndarray, training: bool = False) -> np.ndarray:
        """
        Convolve the kernels over the input.

        Algorithm
        ---------
        1. save the input in self.input;
        2. pad the input with zeros (np.pad) using self._paddings() (do not pad the 1st and last axes);
        3. extract the windows with extract_patches and save them in self.patches -> (n, oh, ow, k, k, c);
        4. reshape the windows to a 2D matrix with one row per window -> (n * oh * ow, k * k * c);
        5. reshape the weights to (k * k * c, n_filters), multiply and add the biases;
        6. reshape the result to (n, oh, ow, n_filters).

        Parameters
        ----------
        input: numpy.ndarray
            Shape (n_examples, height, width, channels).

        Returns
        -------
        numpy.ndarray
            Shape (n_examples, out_height, out_width, n_filters).
        """
        k = self.kernel_size

        self.input = input
        n, _, _, c = input.shape

        pad_h, pad_w = self._paddings()
        padded = np.pad(input, ((0, 0), pad_h, pad_w, (0, 0)))

        self.patches = extract_patches(padded, k, self.stride)
        _, oh, ow = self.patches.shape[:3]

        windows = self.patches.reshape(n * oh * ow, k * k * c)

        output = np.dot(windows, self.weights.reshape(k * k * c, self.n_filters)) + self.biases

        return output.reshape(n, oh, ow, self.n_filters)

    def backward_propagation(self, output_error: np.ndarray) -> np.ndarray:
        """
        Compute the gradients, update the kernels and biases, and return the error of the input.

        Algorithm
        ---------
        1. reshape output_error to E with shape (n * oh * ow, n_filters);
        2. weights_error = windows.T @ E, reshaped to the shape of the weights;
        3. bias_error = sum of E over the rows (keepdims=True);
        4. windows_error = E @ kernels.T, reshaped to (n, oh, ow, k, k, c);
        5. col2im: create a zero array with the padded input shape and, for every (i, j) in the kernel,
           add windows_error[:, :, :, i, j, :] to input_error[:, i:i + s*oh:s, j:j + s*ow:s, :];
        6. remove the padding;
        7. update the weights and the biases with w_opt and b_opt;
        8. return the input error.

        Parameters
        ----------
        output_error: numpy.ndarray
            dE/dY, shape (n_examples, out_height, out_width, n_filters).

        Returns
        -------
        numpy.ndarray
            dE/dX, shape (n_examples, height, width, channels).
        """
        k, s = self.kernel_size, self.stride
        n, oh, ow, _ = output_error.shape
        _, h, w, c = self.input.shape
        pad_h, pad_w = self._paddings()

        E = output_error.reshape(n * oh * ow, self.n_filters)

        windows = self.patches.reshape(n * oh * ow, k * k * c)
        weights_error = np.dot(windows.T, E).reshape(self.weights.shape)

        bias_error = np.sum(E, axis=0, keepdims=True)

        kernels = self.weights.reshape(k * k * c, self.n_filters)
        windows_error = np.dot(E, kernels.T).reshape(n, oh, ow, k, k, c)

        input_error = np.zeros((n, h + pad_h[0] + pad_h[1], w + pad_w[0] + pad_w[1], c))
        for i in range(k):
            for j in range(k):
                input_error[:, i:i + s * oh:s, j:j + s * ow:s, :] += windows_error[:, :, :, i, j, :]

        input_error = input_error[:, pad_h[0]:pad_h[0] + h, pad_w[0]:pad_w[0] + w, :]

        self.weights = self.w_opt.update(self.weights, weights_error)
        self.biases = self.b_opt.update(self.biases, bias_error)

        return input_error


class Flatten(Layer):
    """
    Reshape (n_examples, height, width, channels) into (n_examples, height * width * channels),
    so that a DenseLayer can follow the convolutional part.
    """

    def __init__(self, input_shape: tuple = None):
        super().__init__()
        self._input_shape = input_shape

    def parameters(self) -> int:
        return 0

    def output_shape(self) -> tuple:
        """(height * width * channels,)"""
        return (int(np.prod(self.input_shape())),)

    def forward_propagation(self, input: np.ndarray, training: bool = False) -> np.ndarray:
        """Reshape to (n_examples, height * width * channels)."""
        return input.reshape(input.shape[0], -1)

    def backward_propagation(self, output_error: np.ndarray) -> np.ndarray:
        """Reshape the error back to (n_examples, height, width, channels)."""
        return output_error.reshape((output_error.shape[0],) + tuple(self.input_shape()))

class MaxPooling2D(Layer):
    """
    2D max pooling layer: keeps the maximum of each (pool_size x pool_size) window, per channel.
    It has no learnable parameters.
    """

    def __init__(self, pool_size: int = 2, stride: int = None, input_shape: tuple = None):
        """
        Initialize the max pooling layer.

        Parameters
        ----------
        pool_size: int
            The height and width of each window.
        stride: int
            The step between two consecutive windows (default = pool_size).
        input_shape: tuple
            The shape of one example (height, width, channels). Only needed for the first layer.
        """
        super().__init__()
        self.pool_size = pool_size
        self.stride = stride if stride is not None else pool_size
        self._input_shape = input_shape

        self.input = None
        self.argmax = None

    def parameters(self) -> int:
        """Max pooling has no learnable parameters."""
        return 0

    def output_shape(self) -> tuple:
        """((h - p) // s + 1, (w - p) // s + 1, c)"""
        h, w, c = self.input_shape()
        p, s = self.pool_size, self.stride
        return ((h - p) // s + 1, (w - p) // s + 1, c)

    def forward_propagation(self, input: np.ndarray, training: bool = False) -> np.ndarray:
        """
        Keep the maximum of each window, per channel.

        Algorithm
        ---------
        1. save the input in self.input;
        2. extract the windows with extract_patches -> (n, oh, ow, p, p, c);
        3. put the p * p values of each window in the last axis -> (n, oh, ow, c, p * p);
        4. save the position of the maximum (argmax) and return the maximum.

        Parameters
        ----------
        input: numpy.ndarray
            Shape (n_examples, height, width, channels).

        Returns
        -------
        numpy.ndarray
            Shape (n_examples, out_height, out_width, channels).
        """
        p = self.pool_size
        self.input = input

        patches = extract_patches(input, p, self.stride)
        n, oh, ow, _, _, c = patches.shape
        windows = patches.transpose(0, 1, 2, 5, 3, 4).reshape(n, oh, ow, c, p * p)

        self.argmax = np.argmax(windows, axis=-1)
        return np.max(windows, axis=-1)

    def backward_propagation(self, output_error: np.ndarray) -> np.ndarray:
        """
        The error of each output goes only to the pixel that was the maximum; the other pixels receive 0.

        Parameters
        ----------
        output_error: numpy.ndarray
            dE/dY, shape (n_examples, out_height, out_width, channels).

        Returns
        -------
        numpy.ndarray
            dE/dX, shape (n_examples, height, width, channels).
        """
        p, s = self.pool_size, self.stride

        idx_n, idx_oh, idx_ow, idx_c = np.indices(output_error.shape)
        rows = idx_oh * s + self.argmax // p
        cols = idx_ow * s + self.argmax % p

        input_error = np.zeros(self.input.shape)
        np.add.at(input_error, (idx_n, rows, cols, idx_c), output_error)
        return input_error
