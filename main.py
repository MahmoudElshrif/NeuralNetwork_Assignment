import time

import numpy as np

from GA_toolbox.genetic_algorithm import GeneticAlgorithm
from GA_toolbox.GA_hyperparameters import GAHyperparameters

from GA_toolbox.chromosomes import BinaryChromosome
from GA_toolbox.crossover import MultiPointCrossover
from GA_toolbox.selection import TournamentSelection
from GA_toolbox.mutation import BitFlipMutation
from GA_toolbox.replacement import SteadyStateReplacement
from NeuralNetwork.activations import Linear, ReLU, Sigmoid
from NeuralNetwork.neural_network import NeuralNetwork



features_count = 58

def evaluate_chromosome(chromosome: BinaryChromosome, x_train, y_train, x_test, y_test, epochs = 30):
    mask = np.array(chromosome.genes, dtype=bool)

    # a chromosome with no features can't be trained
    if not mask.any():
        return 1000000.0

    x_train = x_train[:, mask]
    y_train = y_train

    x_test = x_test[:, mask]
    y_test = y_test
    
    
    input_size = int(mask.sum())
    layers = [input_size, 64,32, 1]
    
    nn = NeuralNetwork(layers,[ReLU(), ReLU(), Linear()])
    
    
    nn.train(x_train,y_train,epochs=epochs, learning_rate=0.01,batch_size=128)
    
    return nn.evaluate(x_test,y_test) + 0.0003 * input_size


def make_chormosome():
    ch = BinaryChromosome(length=features_count)
    ch.randomize()
    return ch

def make_chromosome_maker(seed_genes):
    queue = seed_genes

    def maker():
        if queue:                              
            return BinaryChromosome(features_count, genes=queue.pop(0)[1])
        return make_chormosome()               
    return maker

config = GAHyperparameters(
    population_size=10,
    generations=20,
    penalty_weight=10000,
)


def make_algrothim(data,seed_genes=None):
    if(seed_genes == None):
        seed_genes = []
    return GeneticAlgorithm(
        chromosome_maker= make_chromosome_maker(seed_genes),
        replacement=SteadyStateReplacement(maximize=False),
        selection=TournamentSelection(maximize=False,tournament_size=3),
        mutation=BitFlipMutation(),
        crossover=MultiPointCrossover(),
        config=config,
        user_feasibility_function=lambda x: min(1,sum(x.genes)),
        user_fitness_function= lambda x: evaluate_chromosome(x,x_train=data["x_train_ga"],y_train=data["y_train_ga"],x_test=data["x_val"],y_test=data["y_val"])
    )


#################################################################
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler



def prepare_data():
    df = pd.read_csv("OnlineNewsPopularity.csv")
    df.columns = df.columns.str.strip()

    feature_names = [c for c in df.columns if c not in ("url", "timedelta", "shares")]
    assert len(feature_names) == 58

    X = df[feature_names].values
    y = np.log1p(df["shares"].values)


    x_temp, x_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    x_train, x_val, y_train, y_val = train_test_split(x_temp, y_temp, test_size=0.25, random_state=42)


    y_mean, y_std = y_train.mean(), y_train.std()
    y_train = (y_train - y_mean) / y_std
    y_val   = (y_val   - y_mean) / y_std
    y_test  = (y_test  - y_mean) / y_std
    
    scaler = StandardScaler().fit(x_train)
    x_train, x_val, x_test = (np.clip(scaler.transform(a), -5, 5) for a in (x_train, x_val, x_test))
    rng = np.random.default_rng(0)
    idx = rng.choice(len(x_train), 3000, replace=False)
    data = {
        "x_train": x_train, "y_train": y_train,
        "x_val":   x_val,   "y_val":   y_val,
        "x_test":  x_test,  "y_test":  y_test,
        "x_train_ga": x_train[idx], "y_train_ga": y_train[idx]
    }
    return data



data = prepare_data()


full_epochs = 50

all_mask = [1 for i in range(58)]
eval_all = evaluate_chromosome(BinaryChromosome(58,genes=all_mask),data["x_train"],data["y_train"],data["x_val"],data["y_val"],epochs=full_epochs)
best_three = [(eval_all,all_mask)]

print("done")


with open("train results.txt","a", encoding="utf-8") as f:
    gene = "".join([str(i) for i in all_mask])
            
    f.write(f"{gene} {eval_all}\n")
    f.flush()
    index = 1
    while True:
        t = time.time()
        
        gen = make_algrothim(data,seed_genes=best_three)

        best = gen.run()
        
        acc = evaluate_chromosome(best,data["x_train"],data["y_train"],data["x_val"],data["y_val"],epochs=full_epochs)
        
        if best.genes not in [g for _, g in best_three]:
            best_three.append((acc,list(best.genes)))
            best_three.sort(key=lambda t: t[0])
            best_three = best_three[:3]
        
        gene = "".join([str(i) for i in best.genes])
        
        f.write(f"{gene} {acc}\n")
        f.flush()
        print(index, time.time() - t)
        index+=1
