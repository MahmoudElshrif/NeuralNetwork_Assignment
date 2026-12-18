"""
REPLACEMENT OPERATORS

Purpose:
    Decide which chromosomes survive into the next generation.

Structure:
    Define an abstract Replacement class specifying the shared replacement
    interface. Concrete replacement strategies inherit from it.

Input:
    - population: the current population
    - offspring: newly generated and evaluated chromosomes

Output:
    - the next population, returned as a list of chromosomes

Classes to implement:
    - Replacement (abstract base class)
    - GenerationalReplacement(Replacement), with optional elitism
    - SteadyStateReplacement(Replacement)

Implementation notes:
    Replacement should follow the configured population size and preserve
    the best individuals when elitism is enabled. It should not evaluate
    chromosomes itself; evaluation belongs to the GeneticAlgorithm.

    The population size is the size of the current population (the engine
    keeps it equal to the configured population_size), so the next
    population always has the same size. Both strategies take `maximize`
    (default True); for minimisation problems pass maximize=False so that
    the *smaller* fitness counts as better. The input lists are never
    modified; the returned list holds the same chromosome objects.
"""

from abc import ABC, abstractmethod
import math

from GA_toolbox.chromosomes import Chromosome


class Replacement(ABC):
    def __init__(self, maximize: bool = True):
        if not isinstance(maximize, bool):
            raise TypeError("maximize must be a bool")
        self.maximize = maximize

    def _validate_inputs(self, population, offspring) -> None:
        self._validate_group(population, "population", allow_empty=False)
        self._validate_group(offspring, "offspring", allow_empty=True)

    @staticmethod
    def _validate_group(group, name, *, allow_empty) -> None:
        if not isinstance(group, list):
            raise TypeError(f"{name} must be a list")
        if not allow_empty and len(group) == 0:
            raise ValueError(f"{name} cannot be empty")
        for c in group:
            if not isinstance(c, Chromosome):
                raise TypeError(f"{name} must contain only Chromosome objects")
            if c.fitness is None:
                raise ValueError(f"{name} contains a chromosome with no fitness")
            if isinstance(c.fitness, bool) or not isinstance(c.fitness, (int, float)):
                raise TypeError("fitness must be a number")
            if not math.isfinite(c.fitness):
                raise ValueError("fitness must be finite")

    def _best_first(self, group) -> list:
        """New list sorted best to worst (stable for equal fitness)."""
        return sorted(group, key=lambda c: c.fitness, reverse=self.maximize)

    def _is_better(self, a: Chromosome, b: Chromosome) -> bool:
        """True if a is strictly better than b."""
        if not isinstance(a, Chromosome) or not isinstance(b, Chromosome):
            raise TypeError("a and b must be Chromosome objects")
        if a.fitness is None or b.fitness is None:
            raise ValueError("a and b must have fitness values")
        return a.fitness > b.fitness if self.maximize else a.fitness < b.fitness

    @abstractmethod
    def replace(self, population, offspring) -> list:
        ...

    def __call__(self, population, offspring) -> list:
        return self.replace(population, offspring)


class GenerationalReplacement(Replacement):
    """The offspring replace the old generation.

    With elite_count = k > 0 the k best old chromosomes survive unchanged and
    the best (N - k) offspring fill the rest. If there are fewer offspring
    than free places, the gap is filled with the best remaining old
    chromosomes; if there are more, only the best offspring are kept.
    """

    def __init__(self, elite_count: int = 0, maximize: bool = True):
        super().__init__(maximize)
        if isinstance(elite_count, bool) or not isinstance(elite_count, int):
            raise TypeError("elite_count must be an int")
        if elite_count < 0:
            raise ValueError("elite_count cannot be negative")
        self.elite_count = elite_count

    def replace(self, population, offspring) -> list:
        self._validate_inputs(population, offspring)
        size = len(population)
        if self.elite_count > size:
            raise ValueError("elite_count cannot exceed the population size")

        old_sorted = self._best_first(population)
        elites = old_sorted[: self.elite_count]
        free = size - self.elite_count

        new_generation = elites + self._best_first(offspring)[:free]
        if len(new_generation) < size:
            missing = size - len(new_generation)
            new_generation += old_sorted[self.elite_count : self.elite_count + missing]
        return new_generation


class SteadyStateReplacement(Replacement):
    """Each offspring replaces the current worst chromosome, but only if the
    offspring is strictly better. The population size never changes and the
    best chromosome can never be lost. Offspring are handled best first.
    """

    def replace(self, population, offspring) -> list:
        self._validate_inputs(population, offspring)

        next_population = list(population)
        for child in self._best_first(offspring):
            worst_index = 0
            for i in range(1, len(next_population)):
                if self._is_better(next_population[worst_index], next_population[i]):
                    worst_index = i
            if self._is_better(child, next_population[worst_index]):
                next_population[worst_index] = child
        return next_population