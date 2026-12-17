from abc import ABC, abstractmethod
from typing import List, Optional
import os

import numpy as np


class Activation(ABC):
    @abstractmethod
    def calc(self, input):
        raise NotImplementedError
    
    def derivative(self, input):
        raise NotImplementedError



class ReLU(Activation):
    def calc(self, z):
        return self.forward(z)

    def forward(self, z):
        return np.maximum(0, z)

    def derivative(self, z):
        z_array = np.asarray(z)
        return (z_array > 0).astype(
            z_array.dtype if np.issubdtype(z_array.dtype, np.floating) else float
        )


class Sigmoid(Activation):
    def calc(self, z):
        return self.forward(z)

    def forward(self, z):
        z_array = np.asarray(z, dtype=float)
        result = np.empty_like(z_array)
        positive = z_array >= 0
        result[positive] = 1 / (1 + np.exp(-z_array[positive]))
        negative_exp = np.exp(z_array[~positive])
        result[~positive] = negative_exp / (1 + negative_exp)
        return result

    def derivative(self, z):
        z_array = np.asarray(z, dtype=float)
        result = self.forward(z_array)
        return result * (1 - result)

class NeuralNetwork:
    
    def __init__(self, sizes: List[int], activation : Optional[Activation]):
        self.layers = []
        if(activation == None): activation = ReLU()
        for i in range(1,len(sizes)):
            self.layers.append(
                Layer(sizes[i - 1], sizes[i], activation, i == len(sizes) - 1)
            )
    
    def evaluate(self, data, targets=None):
        inputs, expected = self._split_data(data, targets)
        predictions = self.predict(inputs)
        return float(np.mean((predictions - expected) ** 2))
    
    def train(self, data, targets=None, epochs=100, learning_rate=0.01, batch_size=None):
        if (
            targets is not None
            and isinstance(targets, (int, float, np.integer, np.floating))
            and isinstance(epochs, (int, float, np.integer, np.floating))
        ):
            if targets == epochs:
                epochs = int(targets)
            else:
                learning_rate = float(epochs)
                epochs = int(targets)
            targets = None

        inputs, expected = self._split_data(data, targets)

        if len(inputs) != len(expected):
            raise ValueError("Training inputs and targets must contain the same number of samples")

        for _ in range(epochs):
            if batch_size is None:
                batches = [(inputs, expected)]
            else:
                if batch_size <= 0:
                    raise ValueError("batch_size must be positive")
                batches = [
                    (inputs[start:start + batch_size], expected[start:start + batch_size])
                    for start in range(0, len(inputs), batch_size)
                ]

            for batch_inputs, batch_targets in batches:
                predictions = self.predict(batch_inputs)
                gradient = 2 * (predictions - batch_targets) / len(batch_inputs)

                for layer in reversed(self.layers):
                    gradient = layer.backward(gradient, learning_rate)

        return self.evaluate(inputs, expected)
    
    def predict(self, input):
        for i in self.layers:
            input = i.forward(input)
        
        return input
    
    def save_to_file(self,file_name):
        data = {
            "sizes": np.asarray(
                [self.layers[0].in_size] + [layer.layer_size for layer in self.layers],
                dtype=np.int64,
            )
        }
        for index, layer in enumerate(self.layers):
            data[f"weights_{index}"] = layer.weights
            data[f"biases_{index}"] = layer.biases
        np.savez(file_name, **data)
    
    def load_from_file(self,file_name):
        load_name = str(file_name)
        if not load_name.endswith(".npz"):
            load_name_with_extension = load_name + ".npz"
            if not os.path.exists(load_name) and os.path.exists(load_name_with_extension):
                load_name = load_name_with_extension

        with np.load(load_name, allow_pickle=False) as data:
            sizes = data["sizes"].tolist()
            if len(sizes) < 2:
                raise ValueError("Invalid neural network file")

            if len(self.layers) == 0:
                for index, (in_size, layer_size) in enumerate(zip(sizes[:-1], sizes[1:])):
                    self.layers.append(
                        Layer(
                            in_size,
                            layer_size,
                            ReLU(),
                            index == len(sizes) - 2,
                        )
                    )
            elif (
                len(self.layers) != len(sizes) - 1
                or any(
                    layer.in_size != in_size or layer.layer_size != layer_size
                    for layer, in_size, layer_size in zip(
                        self.layers, sizes[:-1], sizes[1:]
                    )
                )
            ):
                raise ValueError("Network architecture does not match the saved file")

            for index, layer in enumerate(self.layers):
                layer.weights = data[f"weights_{index}"].copy()
                layer.biases = data[f"biases_{index}"].copy()

        return self

    @staticmethod
    def _split_data(data, targets):
        if targets is not None:
            inputs = np.asarray(data, dtype=float)
            expected = np.asarray(targets, dtype=float)
        elif (
            isinstance(data, tuple)
            and len(data) == 2
            and (
                isinstance(data[0], np.ndarray)
                or isinstance(data[1], np.ndarray)
            )
        ):
            inputs = np.asarray(data[0], dtype=float)
            expected = np.asarray(data[1], dtype=float)
        elif isinstance(data, (list, tuple)) and len(data) > 0:
            try:
                inputs = np.asarray([sample[0] for sample in data], dtype=float)
                expected = np.asarray([sample[1] for sample in data], dtype=float)
            except (TypeError, IndexError, ValueError):
                raise ValueError(
                    "Data must be (inputs, targets) or an iterable of (input, target) pairs"
                )
        else:
            raise ValueError(
                "Data must be (inputs, targets) or an iterable of (input, target) pairs"
            )

        if inputs.ndim == 1:
            inputs = inputs.reshape(1, -1)
        if expected.ndim == 1:
            expected = expected.reshape(-1, 1)

        return inputs, expected


class Layer:
    def __init__(self,in_size, layer_size, activation : Activation, is_output = False):
        self.in_size = in_size
        self.layer_size = layer_size
        self.activation = activation
        self.is_output = is_output
        
        self.weights = np.random.randn(self.in_size,self.layer_size)
        self.biases = np.random.randn(self.layer_size)
    
    def forward(self, inputs):
        inputs = np.asarray(inputs, dtype=float)
        self.last_input = inputs
        self.z = inputs @ self.weights + self.biases
        self.output = self.activation.calc(self.z)
        return self.output
    
    def backward(self, gradient, learning_rate=0.01):
        gradient = np.asarray(gradient, dtype=float)

        if gradient.shape != self.output.shape:
            gradient = gradient.reshape(self.output.shape)

        delta = gradient * self.activation.derivative(self.z)

        input_gradient = delta @ self.weights.T
        batch_size = self.last_input.shape[0] if self.last_input.ndim > 1 else 1
        self.weights -= learning_rate * (self.last_input.reshape(-1, self.in_size).T @ delta.reshape(-1, self.layer_size)) / batch_size
        self.biases -= learning_rate * np.mean(delta.reshape(-1, self.layer_size), axis=0)

        return input_gradient