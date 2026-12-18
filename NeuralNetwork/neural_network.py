from abc import ABC, abstractmethod
from typing import List, Optional
from NeuralNetwork.activations import *

import numpy as np


class ErrorMessure(ABC):
    @abstractmethod
    def forward(self, x, y):
        pass
    
    @abstractmethod
    def backward(self,x , y):
        pass
    

class MSE(ErrorMessure):
    def forward(self, x, y):
        return np.mean((x - y) ** 2)
    
    def backward(self,x, y):
        return 2 * (x - y) / x.size



class NeuralNetwork:
    def __init__(self, sizes: List[int], activation : Optional[List[Activation]] = None):
        self.layers = []
        if(activation == None):
            activation = [ReLU()]
        for i in range(1,len(sizes)):
            act = activation[(i - 1) % len(activation)]
            self.layers.append(Layer(sizes[i - 1],sizes[i], act, (i == len(sizes) - 1)))
    
    def evaluate(self, X, y, loss=None):
        loss = loss or MSE()
        y = np.asarray(y, dtype=float).reshape(len(X), -1)
        return loss.forward(self.predict(X), y)
    
    def train(self, X, y, epochs=1000, learning_rate=0.001, loss=None, shuffle=True, batch_size = 256):
        loss = loss or MSE()
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(len(X), -1)
        n, history = len(X), []

        for epoch in range(epochs):
            order = np.random.permutation(n) if shuffle else np.arange(n)
            total = 0.0
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                pred = self.predict(X[idx])
                total += loss.forward(pred, y[idx]) * len(idx)
                grad = loss.backward(pred, y[idx])
                for layer in self.layers[::-1]:
                    grad = layer.backward(grad, learning_rate)
            history.append(total / n)
            
        return history

    
    def predict(self, input):
        for i in self.layers:
            input = i.forward(input)
        
        return input
    
    def save_to_file(self,file_name):
        data = [len(self.layers)] + [i.layer_size for i in self.layers]
        
        for i in self.layers:
            data += i.get_as_list()
        with open(file_name,"w") as f:
            for i in data:
                f.write(f"{i}\n")
    
    @staticmethod
    def load_from_file(file_name):
        data = []
        with open(file_name, "r") as f:
            data = [i.strip() for i in f.readlines()]
        
        layers_count = int(data[0])
        layer_sizes = []
        for i in range(layers_count):
            layer_sizes.append(int(data[i + 1]))
        
        nn = NeuralNetwork(sizes= layer_sizes)
        
        
        index = 1 + layers_count
        
        layers = []
        while(index < len(data)):
            in_size = int(data[index])
            layer_size = int(data[index + 1])
            activation = Activation.from_string(data[index + 2])
            index += 3
            
            weights = np.zeros((in_size,layer_size))
            for x in range(in_size):
                for y in range(layer_size):
                    weights[x,y] = float(data[index])
                    index += 1
                    
            biases = np.zeros(layer_size)
            for i in range(layer_size):
                biases[i] = data[index]
                index += 1
            
            layer = Layer(in_size,layer_size,activation)
            layer.weights = weights
            layer.biases = biases
            
            layers.append(layer)
        
        nn.layers = layers
        
        return nn
            


class Layer:
    def __init__(self,in_size, layer_size, activation : Activation, is_output = False):
        self.in_size = in_size
        self.layer_size = layer_size
        self.activation = activation
        self.is_output = is_output
        
        self.weights = np.random.randn(self.in_size,self.layer_size) * np.sqrt(2.0 / in_size)
        self.biases = np.zeros(self.layer_size)
        
        self.last_inputs = None
        self.last_z = None
        
    
    def forward(self, inputs):
        inputs = np.atleast_2d(np.asarray(inputs, dtype=float))
        self.last_inputs = inputs
        self.last_z = inputs @ self.weights + self.biases
        return self.activation.forward(self.last_z)
    
    def backward(self, graident, learning_rate = 0.001):
        delta = graident * self.activation.derivative(self.last_z)    

        dW = self.last_inputs.T @ delta                            
        db = delta.sum(axis=0)                                

        grad_input = delta @ self.weights.T                          

        self.weights -= learning_rate * dW
        self.biases -= learning_rate * db

        return grad_input

    def get_as_list(self):
        data = [self.in_size,self.layer_size ,str(self.activation)]
        for x in range(self.in_size):
            for y in range(self.layer_size):
                data.append(self.weights[x,y])
        for x in range(self.layer_size):
            data.append(self.biases[x])
        
        return data
        