import random

import numpy as np

from activations import Linear
from neural_network import NeuralNetwork

random.seed(3)
np.random.seed(3)

data_size = 300
input_size = 5

scale_numbers = [random.randrange(-100, 100) / 10.0 for _ in range(input_size)]

X, Y = [], []
for _ in range(data_size):
    inputs = [random.randrange(-100, 100) for _ in range(input_size)]
    X.append(inputs)
    Y.append(sum(w * x for w, x in zip(scale_numbers, inputs)))

X = np.array(X, dtype=float) / 100.0                # inputs now in [-1, 1]
Y = np.array(Y, dtype=float)

x_train, y_train = X[:-100], Y[:-100]
x_test, y_test = X[-100:], Y[-100:]

# standardize targets using TRAIN statistics only
y_mean, y_std = y_train.mean(), y_train.std()
y_train = ((y_train - y_mean) / y_std).reshape(-1, 1)
y_test = ((y_test - y_mean) / y_std).reshape(-1, 1)

nn = NeuralNetwork([input_size, 4, 5, 1], [Linear()])           # ReLU hidden, Linear output

print("baseline (predict the mean):", np.mean(y_test ** 2))   # ~1.0
print("before training:", nn.evaluate(x_test, y_test))

history = nn.train(x_train, y_train, epochs=200, learning_rate=0.01)
print("train loss, first/last epoch:", history[0], history[-1])
print("test loss after training:", nn.evaluate(x_test, y_test))

# save / load round trip
nn.save_to_file("saved.txt")
nn2 = NeuralNetwork.load_from_file("saved.txt")
same = np.allclose([nn.predict(x) for x in x_test], [nn2.predict(x) for x in x_test])
print("loaded model matches:", same)

# a few predictions in the original units
for x, t in list(zip(x_test, y_test))[:3]:
    print(nn.predict(x)[0] * y_std + y_mean, "vs", t[0] * y_std + y_mean)