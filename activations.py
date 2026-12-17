from abc import ABC, abstractmethod
import numpy as np

class Activation(ABC):
    @abstractmethod
    def forward(self, input):
        pass
    
    @abstractmethod
    def derivative(self, input):
        pass
    
    @staticmethod
    def from_string(act):
        act = act.strip().lower()
        if(act == "relu"):
            return ReLU()
        elif(act == "sigmoid"):
            return Sigmoid()
        elif(act == "linear"):
            return Linear()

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

class Linear(Activation):
    def forward(self,z):
        return z
    
    def derivative(self,z):
        return 1
    
    def __str__(self):
        return "linear"