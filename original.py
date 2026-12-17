from abc import ABC, abstractmethod
from typing import List

import numpy as np


class Activation(ABC):
    @abstractmethod
    def calc(self, input):
        pass
    
    def derivative(self, input):
        pass



class ReLU(Activation):
    def forward(self, z):
        return np.maximum(0, z)

    def derivative(self, z):
        return (z > 0).astype(z.dtype)

class NeuralNetwork:
    
    def __init__(self, sizes: List[int], activation : Activation):
        self.layers = []
        for i in range(1,len(sizes)):
            self.layers.append(Layer(sizes[i - 1],sizes[i]), activation, (i == len(sizes) - 1))
    
    def evaluate(self):
        pass
    
    def train(self):
        pass
    
    def predict(self, input):
        for i in self.layers:
            input = i.forward(input)
        
        return input
    
    def save_to_file(self,file_name):
        pass
    
    def load_from_file(self,file_name):
        pass


class Layer:
    def __init__(self,in_size, layer_size, activation : Activation, is_output = False):
        self.in_size = in_size
        self.layer_size = layer_size
        self.activation = activation
        self.is_output = is_output
        
        self.weights = np.random.randn(self.in_size,self.layer_size)
        self.biases = np.random.randn(self.layer_size)
    
    def forward(self, inputs):
        pass
    
    def backward(self):
        pass