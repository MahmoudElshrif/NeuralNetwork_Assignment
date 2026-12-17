from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np


class Activation(ABC):
    @abstractmethod
    def forward(self, input):
        pass
    
    @abstractmethod
    def derivative(self, input):
        pass


class ReLU(Activation):
    def forward(self, z):
        return np.maximum(0, z)

    def derivative(self, z):
        return (z > 0).astype(z.dtype)

    def __str__(self):
        return "relu"

class Sigmoid(Activation):
    def forward(self, z):
        return 1 / (1 + np.exp(-z))

    def derivative(self, z):
        s = self.forward(z)
        return s * (1 - s)

    def __str__(self):
        return "sigmoid"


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
    
    def __init__(self, sizes: List[int], activation : Optional[List[Activation]] = []):
        self.layers = []
        for i in range(1,len(sizes)):
            act = ReLU()
            if(i < len(activation)):
                act = activation[i]
            self.layers.append(Layer(sizes[i - 1],sizes[i], act, (i == len(sizes) - 1)))
    
    def evaluate(self):
        pass
    
    def train(self, learning_rate = 0.01):
        pass
    
    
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
            activation = data[index + 2]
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
        
        self.weights = np.random.randn(self.in_size,self.layer_size)
        self.biases = np.random.randn(self.layer_size)
        
        self.last_inputs = None
        self.last_z = None
        
    
    def forward(self, inputs):
        inputs = np.asarray(inputs)
        self.last_inputs = inputs
        self.last_z = inputs @ self.weights + self.biases
        return self.activation.forward(self.last_z)
    
    def backward(self, graident, learning_rate = 0.01):
        pass

    def get_as_list(self):
        data = [self.in_size,self.layer_size ,str(self.activation)]
        for x in range(self.in_size):
            for y in range(self.layer_size):
                data.append(self.weights[x,y])
        for x in range(self.layer_size):
            data.append(self.biases[x])
        
        return data
        