"""
CROSSOVER OPERATORS

Purpose:
    Combine the genes of two parent chromosomes to create offspring.

Structure:
    Crossover is the abstract base class. Its public method `crossover`
    validates the parents, copies them, asks the concrete strategy for the
    new gene lists, and loads them into the children with set_genes(...)
    (which re-validates the genes and invalidates cached fitness/violation).
    Concrete strategies only implement `_crossover_genes`.

Input:
    - parent1, parent2: chromosomes of the same type and shape

Output:
    - (child1, child2); the parents are never modified

Classes:
    - Crossover (abstract)
    - MultiPointCrossover: Binary, Integer and Float chromosomes
    - OrderCrossover (OX1): Permutation chromosomes

Note:
    MultiPointCrossover cannot support PermutationChromosome: swapping
    segments of two permutations creates duplicate values, which is invalid.
    It rejects permutations with a clear error; use OrderCrossover instead.
    The GeneticAlgorithm decides *whether* crossover happens (Pc); these
    classes always perform it when called.
"""
from abc import ABC, abstractmethod
import random

from GA_toolbox.chromosomes import (
    Chromosome,
    BinaryChromosome,
    IntegerChromosome,
    FloatChromosome,
    PermutationChromosome,
)


class Crossover(ABC):
    def crossover(self, parent1: Chromosome, parent2: Chromosome):
        """Return two children; parents stay unchanged."""
        self._validate_parents(parent1, parent2)
        genes1, genes2 = self._crossover_genes(parent1.genes, parent2.genes)

        child1 = parent1.copy()
        child2 = parent2.copy()
        child1.set_genes(genes1)
        child2.set_genes(genes2)
        return child1, child2

    def __call__(self, parent1, parent2):
        return self.crossover(parent1, parent2)

    @abstractmethod
    def _crossover_genes(self, genes1: list, genes2: list) -> tuple[list, list]:
        """Return two new gene lists (never modify the inputs)."""
        ...

    def _validate_parents(self, parent1, parent2) -> None:
        if not isinstance(parent1, Chromosome) or not isinstance(parent2, Chromosome):
            raise TypeError("parents must be Chromosome instances")
        if type(parent1) is not type(parent2):
            raise TypeError("parents must be the same chromosome type")
        if len(parent1) != len(parent2):
            raise ValueError("parents must have the same length")
        if len(parent1) == 0 or parent1.genes == [] or parent2.genes == []:
            raise ValueError("parents must have genes (randomize or set them first)")

        # Same search space: bounds / value range must match.
        for attr in ("bounds", "lower_value", "higher_value"):
            if getattr(parent1, attr, None) != getattr(parent2, attr, None):
                raise ValueError(f"parents must have the same {attr}")


class MultiPointCrossover(Crossover):
    """k cut points; segments alternate between the parents.

    Supports Binary, Integer and Float chromosomes. Genes stay at their own
    position, so per-gene bounds remain valid.
    """

    SUPPORTED = (BinaryChromosome, IntegerChromosome, FloatChromosome)

    def __init__(self, num_points: int = 2):
        if isinstance(num_points, bool) or not isinstance(num_points, int):
            raise TypeError("num_points must be an int")
        if num_points < 1:
            raise ValueError("num_points must be at least 1")
        self.num_points = num_points

    def _validate_parents(self, parent1, parent2) -> None:
        super()._validate_parents(parent1, parent2)
        if not isinstance(parent1, self.SUPPORTED):
            raise TypeError(
                f"MultiPointCrossover does not support {type(parent1).__name__}; "
                "use OrderCrossover for permutations"
            )
        if self.num_points > len(parent1) - 1:
            raise ValueError(
                f"num_points ({self.num_points}) must be at most length - 1 "
                f"({len(parent1) - 1})"
            )

    def _crossover_genes(self, genes1, genes2):
        length = len(genes1)
        cuts = sorted(random.sample(range(1, length), self.num_points))
        bounds = [0] + cuts + [length]

        child1, child2 = [], []
        for i in range(len(bounds) - 1):
            a, b = bounds[i], bounds[i + 1]
            first, second = (genes1, genes2) if i % 2 == 0 else (genes2, genes1)
            child1.extend(first[a:b])
            child2.extend(second[a:b])
        return child1, child2


class OrderCrossover(Crossover):
    """Order crossover (OX1) for permutation chromosomes.

    1. Pick a random slice [start, end).
    2. The child keeps the donor parent's slice in the same positions.
    3. Starting just after the slice, wrapping around, the remaining
       positions are filled with the other parent's genes in that parent's
       order, skipping genes already in the slice.
    """

    def _validate_parents(self, parent1, parent2) -> None:
        super()._validate_parents(parent1, parent2)
        if not isinstance(parent1, PermutationChromosome):
            raise TypeError("OrderCrossover only supports PermutationChromosome")
        if set(parent1.genes) != set(parent2.genes):
            raise ValueError("parents must contain exactly the same set of values")

    def _crossover_genes(self, genes1, genes2):
        length = len(genes1)
        if length < 2:
            return genes1.copy(), genes2.copy()
        start, end = sorted(random.sample(range(length + 1), 2))
        return (
            self._build_child(genes1, genes2, start, end),
            self._build_child(genes2, genes1, start, end),
        )

    @staticmethod
    def _build_child(donor, filler, start, end):
        length = len(donor)
        child = [None] * length
        child[start:end] = donor[start:end]
        kept = set(donor[start:end])

        pos = end % length
        for i in range(length):
            gene = filler[(end + i) % length]
            if gene in kept:
                continue
            child[pos] = gene
            pos = (pos + 1) % length
        return child