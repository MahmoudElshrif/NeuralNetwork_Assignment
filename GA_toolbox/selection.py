"""
SELECTION OPERATORS

Purpose:
    Choose parent chromosomes from the current population for reproduction.

Input:
    - population: a list of evaluated chromosomes (fitness is not None)
    - count: number of parents to select

Output:
    - a list of `count` chromosomes (the same objects as in the population,
      never modified; selection is with replacement, so one chromosome can
      appear several times). Crossover copies its parents, so sharing
      references is safe.

Fitness direction:
    Every selection takes `maximize` (default True). For a minimisation
    problem such as CVRP distance, pass maximize=False and the *smaller*
    fitness wins. Constraint handling (e.g. a penalty) is expected to be
    already inside `fitness`.

Classes:
    - Selection (abstract)
    - TournamentSelection
    - RouletteWheelSelection
"""

from abc import ABC, abstractmethod
from bisect import bisect_right
import math
import random

from GA_toolbox.chromosomes import Chromosome


class Selection(ABC):
    def __init__(self, maximize: bool = True):
        if not isinstance(maximize, bool):
            raise TypeError("maximize must be a bool")
        self.maximize = maximize

    def _validate_inputs(self, population, count):
        if not isinstance(population, list):
            raise TypeError("population must be a list")
        if len(population) == 0:
            raise ValueError("population cannot be empty")
        for pop in population:
            if not isinstance(pop, Chromosome):
                raise TypeError("population must contain only Chromosome objects")
            if pop.fitness is None:
                raise ValueError("population contains a chromosome with no fitness")
            if isinstance(pop.fitness, bool) or not isinstance(pop.fitness, (int, float)):
                raise TypeError("fitness must be a number")
            if not math.isfinite(pop.fitness):
                raise ValueError("fitness must be finite")

        if not isinstance(count, int) or isinstance(count, bool):
            raise TypeError("count must be an int")
        if count < 0:
            raise ValueError("count cannot be negative")

    def _better(self, a: Chromosome, b: Chromosome) -> Chromosome:
        """Return the better of two chromosomes (ties go to a)."""
        if not isinstance(a, Chromosome) or not isinstance(b, Chromosome):
            raise TypeError("a and b must be Chromosome instances")
        if a.fitness is None or b.fitness is None:
            raise ValueError("a and b must have fitness values")
        
        if self.maximize:
            return b if b.fitness > a.fitness else a
        return b if b.fitness < a.fitness else a

    @abstractmethod
    def select(self, population, count) -> list:
        ...

    def __call__(self, population, count) -> list:
        return self.select(population, count)


class TournamentSelection(Selection):
    """Repeat `count` times: draw `tournament_size` distinct chromosomes at
    random and keep the best one. Larger tournaments = stronger pressure.
    Works with negative fitness and with minimisation without any scaling.
    """

    def __init__(self, tournament_size: int = 3, maximize: bool = True):
        super().__init__(maximize)
        if isinstance(tournament_size, bool) or not isinstance(tournament_size, int):
            raise TypeError("tournament_size must be an int")
        if tournament_size < 1:
            raise ValueError("tournament_size must be at least 1")
        self.tournament_size = tournament_size

    def select(self, population, count) -> list:
        self._validate_inputs(population, count)
        if self.tournament_size > len(population):
            raise ValueError("tournament_size cannot exceed the population size")

        selected = []
        for _ in range(count):
            contestants = random.sample(population, self.tournament_size)
            winner = contestants[0]
            for challenger in contestants[1:]:
                winner = self._better(winner, challenger)
            selected.append(winner)
        return selected


class RouletteWheelSelection(Selection):
    """Slice size proportional to fitness: p_i = f_i / sum(f).

    Roulette needs non-negative weights where bigger is better, so:
      - maximising with all fitness >= 0: weights = fitness (classic form)
      - otherwise (negative fitness, or minimising): scores are shifted so
        the best gets the largest weight and the worst gets weight 0.
    If every weight is 0 (all chromosomes equal) the choice is uniform.
    """

    def _weights(self, population):
        scores = [c.fitness if self.maximize else -c.fitness for c in population]
        lowest = min(scores)
        if lowest < 0:
            scores = [s - lowest for s in scores]
        return scores

    def select(self, population, count) -> list:
        self._validate_inputs(population, count)

        weights = self._weights(population)
        cumulative = []
        total = 0.0
        for w in weights:
            total += w
            cumulative.append(total)

        if total == 0:
            return [random.choice(population) for _ in range(count)]

        selected = []
        for _ in range(count):
            spin = random.uniform(0, total)
            index = bisect_right(cumulative, spin)
            if index == len(population):  # spin == total: take the last real slice
                index = max(i for i, w in enumerate(weights) if w > 0)
            selected.append(population[index])
        return selected