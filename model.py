"""A small residual CNN in NumPy. Each 5 x 5 patch predicts its centre cell."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class ResidualCNN:
    def __init__(self, seed=7):
        rng = np.random.default_rng(seed)

        def kernel(inputs, outputs):
            return (rng.normal(size=(inputs, outputs)) * np.sqrt(2 / inputs)).astype(np.float32)

        self.weights = [
            kernel(3 * 3 * 2, 12), np.zeros(12, np.float32),
            kernel(3 * 3 * 12, 16), np.zeros(16, np.float32),
            np.zeros(16, np.float32), np.zeros(1, np.float32),
        ]
        self.first_moment = [np.zeros_like(w) for w in self.weights]
        self.second_moment = [np.zeros_like(w) for w in self.weights]
        self.step = 0

    def forward(self, patches):
        w1, b1, w2, b2, head, bias = self.weights
        windows = sliding_window_view(patches, (3, 3), axis=(1, 2))
        windows = windows.transpose(0, 1, 2, 4, 5, 3).reshape(-1, w1.shape[0])
        first = np.maximum(windows @ w1 + b1, 0)
        # A second valid 3 x 3 convolution covers all nine spatial positions.
        first = first.reshape(len(patches), w2.shape[0])
        second = np.maximum(first @ w2 + b2, 0)
        return second @ head + bias, (windows, first, second)

    def backward(self, cache, output_gradient):
        windows, first, second = cache
        w1, _, w2, _, head, _ = self.weights
        g2 = output_gradient[:, None] * head * (second > 0)
        g1 = ((g2 @ w2.T) * (first > 0)).reshape(-1, w1.shape[1])
        return [
            windows.T @ g1, g1.sum(axis=0),
            first.T @ g2, g2.sum(axis=0),
            second.T @ output_gradient, output_gradient.sum(keepdims=True),
        ]

    def train_batch(self, patches, residuals, rate=0.001):
        estimate, cache = self.forward(patches)
        # Derivative of mean Huber loss with transition at one metre.
        derivative = np.clip(estimate - residuals, -1.0, 1.0) / len(patches)
        gradients = self.backward(cache, derivative)
        self.step += 1
        for w, m, v, g in zip(self.weights, self.first_moment, self.second_moment, gradients):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g**2
            m_hat = m / (1.0 - 0.9**self.step)
            v_hat = v / (1.0 - 0.999**self.step)
            w -= rate * m_hat / (np.sqrt(v_hat) + 1e-8)

    def predict(self, patches):
        chunks = [self.forward(patches[i:i + 512])[0] for i in range(0, len(patches), 512)]
        return np.concatenate(chunks)
