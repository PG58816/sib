from unittest import TestCase

import numpy as np

from si.neural_networks.activation import ReLUActivation, SoftmaxActivation
from si.neural_networks.convolutional import Conv2D, Flatten, MaxPooling2D
from si.neural_networks.layers import DenseLayer
from si.neural_networks.losses import CategoricalCrossEntropy, MeanSquaredError
from si.neural_networks.neural_network import NeuralNetwork
from si.neural_networks.optimizers import SGD


class Recorder:
    """'Fake' optimizer that keeps the gradient and does not change the weights."""
    def update(self, w, grad):
        self.grad = grad
        return w


def numerical_gradient(f, x, eps = 1e-6):
    """Numerical gradient of the scalar function f with respect to the array x: (E(w + e) - E(w - e)) / 2e."""
    grad = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        original = x[idx]
        x[idx] = original + eps
        f_plus = f()
        x[idx] = original - eps
        f_minus = f()
        x[idx] = original
        grad[idx] = (f_plus - f_minus) / (2 * eps)
    return grad


class TestConv2D(TestCase):
    def test_slide_example(self):
        X = np.array([[3, 0, 1, 2, 7, 4],
                      [1, 5, 8, 9, 3, 1],
                      [2, 7, 2, 5, 1, 3],
                      [0, 1, 3, 1, 7, 8],
                      [4, 2, 1, 6, 2, 8],
                      [2, 4, 5, 2, 3, 9]], dtype = float).reshape(1, 6, 6, 1)
        kernel = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype = float)

        conv = Conv2D(1, 3, input_shape = (6, 6, 1)).initialize()
        conv.weights = kernel.reshape(3, 3, 1, 1)
        out = conv.forward_propagation(X)[0, :, :, 0]

        expected = np.array([[ -5,  -4,  0,   8],
                             [-10,  -2,  2,   3],
                             [  0,  -2, -4,  -7],
                             [ -3,  -2, -3, -16]])
        np.testing.assert_allclose(out, expected)

    def test_vertical_edges(self):
        X = np.tile([10, 10, 10, 0, 0, 0], (6, 1)).astype(float).reshape(1, 6, 6, 1)
        conv = Conv2D(1, 3, input_shape = (6, 6, 1)).initialize()
        conv.weights = np.array([[1, 0, -1]] * 3, dtype = float).reshape(3, 3, 1, 1)

        np.testing.assert_allclose(conv.forward_propagation(X)[0, :, :, 0], np.tile([0, 30, 30, 0], (4, 1)))

    def test_shapes_and_parameters(self):
        np.random.seed(0)
        conv = Conv2D(8, 3, input_shape = (28, 28, 1)).initialize()

        self.assertEqual(conv.output_shape(), (26, 26, 8))
        self.assertEqual(conv.parameters(), 80)
        self.assertEqual(conv.weights.shape, (3, 3, 1, 8))
        self.assertEqual(conv.biases.shape, (1, 8))
        self.assertTrue(np.all(conv.biases == 0))
        self.assertEqual(conv.forward_propagation(np.random.rand(2, 28, 28, 1)).shape, (2, 26, 26, 8))

    def test_he_initialization(self):
        np.random.seed(0)
        conv = Conv2D(64, 3, input_shape = (10, 10, 16)).initialize()
        self.assertAlmostEqual(np.std(conv.weights), np.sqrt(2 / (3 * 3 * 16)), delta = 0.01)

    def test_padding_and_stride(self):
        X = np.random.rand(2, 7, 7, 3)
        cases = [('valid', 1, (5, 5)), ('same', 1, (7, 7)), ('same', 2, (4, 4)), (1, 1, (7, 7)), (2, 2, (5, 5)), ('valid', 2, (3, 3))]

        for padding, stride, (oh, ow) in cases:
            conv = Conv2D(4, 3, stride = stride, padding = padding, input_shape = (7, 7, 3)).initialize()
            self.assertEqual(conv.output_shape(), (oh, ow, 4))
            self.assertEqual(conv.forward_propagation(X).shape, (2, oh, ow, 4))

    def test_gradients(self):
        loss = MeanSquaredError()

        for padding, stride in [('valid', 1), ('same', 1), ('same', 2), (1, 2)]:
            np.random.seed(1)
            X    = np.random.randn(2, 5, 5, 2)
            conv = Conv2D(3, 3, stride = stride, padding = padding, input_shape = (5, 5, 2))
            conv.initialize(Recorder())
            Y    = np.random.randn(2, *conv.output_shape())

            error = lambda: loss.loss(Y, conv.forward_propagation(X))
            out   = conv.forward_propagation(X)
            input_error = conv.backward_propagation(loss.derivative(Y, out))

            np.testing.assert_allclose(conv.w_opt.grad, numerical_gradient(error, conv.weights), atol = 1e-6)
            np.testing.assert_allclose(conv.b_opt.grad, numerical_gradient(error, conv.biases), atol = 1e-6)
            np.testing.assert_allclose(input_error, numerical_gradient(error, X), atol = 1e-6)

    def test_backward_updates_weights(self):
        conv = Conv2D(2, 3, input_shape = (5, 5, 1)).initialize(SGD(learning_rate = 0.1))
        old  = conv.weights.copy()
        conv.forward_propagation(np.random.rand(1, 5, 5, 1))
        conv.backward_propagation(np.ones((1, 3, 3, 2)))
        self.assertFalse(np.allclose(conv.weights, old))


class TestMaxPooling2D(TestCase):

    def test_slide_example(self):
        X = np.array([[1, 3, 2, 1],
                      [2, 9, 1, 1],
                      [1, 3, 2, 3],
                      [5, 6, 1, 2]], dtype = float).reshape(1, 4, 4, 1)
        pool = MaxPooling2D(2)
        pool.set_input_shape((4, 4, 1))

        np.testing.assert_allclose(pool.forward_propagation(X)[0, :, :, 0], [[9, 2], [6, 3]])
        self.assertEqual(pool.output_shape(), (2, 2, 1))
        self.assertEqual(pool.parameters(), 0)

        error = pool.backward_propagation(np.array([[1, 2], [3, 4]], dtype = float).reshape(1, 2, 2, 1))[0, :, :, 0]
        np.testing.assert_allclose(error, [[0, 0, 2, 0],
                                           [0, 1, 0, 0],
                                           [0, 0, 0, 4],
                                           [0, 3, 0, 0]])

    def test_channels_and_shapes(self):
        pool = MaxPooling2D(2, input_shape = (26, 26, 8))
        self.assertEqual(pool.stride, 2)
        self.assertEqual(pool.output_shape(), (13, 13, 8))

        X = np.random.rand(3, 26, 26, 8)
        out = pool.forward_propagation(X)
        self.assertEqual(out.shape, (3, 13, 13, 8))
        np.testing.assert_allclose(out[1, 4, 5, 6], X[1, 8:10, 10:12, 6].max())

        pool3 = MaxPooling2D(3, stride = 1, input_shape = (7, 7, 2))
        self.assertEqual(pool3.output_shape(), (5, 5, 2))
        self.assertEqual(pool3.forward_propagation(np.random.rand(1, 7, 7, 2)).shape, (1, 5, 5, 2))

    def test_gradients(self):
        loss = MeanSquaredError()

        for pool_size, stride in [(2, 2), (3, 1), (2, 1)]:
            np.random.seed(2)
            X    = np.random.randn(2, 6, 6, 3)
            pool = MaxPooling2D(pool_size, stride = stride, input_shape = (6, 6, 3))
            Y    = np.random.randn(2, *pool.output_shape())

            out = pool.forward_propagation(X)
            input_error = pool.backward_propagation(loss.derivative(Y, out))
            num = numerical_gradient(lambda: loss.loss(Y, pool.forward_propagation(X)), X)

            np.testing.assert_allclose(input_error, num, atol = 1e-6)


class TestFlatten(TestCase):

    def test_flatten(self):
        flatten = Flatten(input_shape = (13, 13, 8))
        X = np.random.rand(4, 13, 13, 8)
        out = flatten.forward_propagation(X)

        self.assertEqual(out.shape, (4, 1352))
        self.assertEqual(flatten.output_shape(), (1352, ))
        self.assertEqual(flatten.parameters(), 0)
        np.testing.assert_array_equal(flatten.backward_propagation(out), X)


class TestSoftmaxBackward(TestCase):

    def test_jacobian(self):
        np.random.seed(3)
        X = np.random.randn(4, 5)
        E = np.random.randn(4, 5)
        softmax = SoftmaxActivation()

        softmax.forward_propagation(X)
        input_error = softmax.backward_propagation(E)
        num = numerical_gradient(lambda: np.sum(E * softmax.activation_function(X)), X)

        np.testing.assert_allclose(input_error, num, atol = 1e-6)

    def test_with_categorical_cross_entropy(self):
        np.random.seed(4)
        X = np.random.randn(6, 3)
        y = np.eye(3)[np.random.randint(0, 3, 6)]
        softmax, cce = SoftmaxActivation(), CategoricalCrossEntropy()

        p = softmax.forward_propagation(X)
        np.testing.assert_allclose(softmax.backward_propagation(cce.derivative(y, p)), p - y, atol = 1e-10)


class TestCNN(TestCase):

    def test_network(self):
        np.random.seed(0)
        net = NeuralNetwork(epochs = 1, batch_size = 4, optimizer = SGD, learning_rate = 0.003, momentum = 0.9,
                            loss = CategoricalCrossEntropy)
        net.add(Conv2D(8, 3, input_shape = (28, 28, 1)))
        net.add(ReLUActivation())
        net.add(MaxPooling2D(2))
        net.add(Flatten())
        net.add(DenseLayer(10))
        net.add(SoftmaxActivation())

        self.assertEqual([layer.output_shape() for layer in net.layers],
                         [(26, 26, 8), (26, 26, 8), (13, 13, 8), (1352, ), (10, ), (10, )])
        self.assertEqual(sum(layer.parameters() for layer in net.layers), 80 + 1352 * 10 + 10)

    def test_learns_simple_patterns(self):
        np.random.seed(1)
        n = 200
        X = np.random.rand(n, 8, 8, 1) * 0.1
        labels = np.random.randint(0, 2, n)
        positions = np.random.randint(1, 7, n)
        for i in range(n):
            if labels[i] == 0:
                X[i, :, positions[i], 0] = 1
            else:
                X[i, positions[i], :, 0] = 1
        y = np.eye(2)[labels]

        from si.data.dataset import Dataset
        dataset = Dataset(X, y)

        net = NeuralNetwork(epochs = 10, batch_size = 16, optimizer = SGD, learning_rate = 0.05, momentum = 0.9,
                            loss = CategoricalCrossEntropy)
        net.add(Conv2D(4, 3, input_shape = (8, 8, 1)))
        net.add(ReLUActivation())
        net.add(MaxPooling2D(2))
        net.add(Flatten())
        net.add(DenseLayer(2))
        net.add(SoftmaxActivation())
        net.fit(dataset)

        self.assertGreater(net.score(dataset), 0.95)
