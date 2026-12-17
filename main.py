from nerual_network import NeuralNetwork, ReLU, Sigmoid


nn = NeuralNetwork.load_from_file("test.txt")


nn.save_to_file("compare.txt")