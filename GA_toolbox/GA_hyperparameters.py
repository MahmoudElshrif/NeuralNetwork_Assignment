from dataclasses import dataclass

@dataclass
class GAHyperparameters:
    population_size: int = 100
    generations: int = 200
    crossover_rate: float = 0.8
    mutation_rate: float = 0.05
    elite_count: int = 2
    penalty_weight: float = 1000.0