"""
MUTATION OPERATORS

Purpose:
    Introduce variation by changing genes in a chromosome.

Structure:
    Define an abstract Mutation class specifying the shared mutation
    interface. Concrete mutation strategies inherit from it.

Input:
    - chromosome: a chromosome to mutate

Output:
    - the mutated chromosome (the strategy may mutate the supplied object)
    - update genes through set_genes(...) so cached evaluation values reset

Classes to implement:
    - Mutation (abstract base class)
    - BitFlipMutation(Mutation)
    - SwapMutation(Mutation)
    - UniformMutation(Mutation)

Implementation notes:
    The GeneticAlgorithm decides whether mutation happens and passes child
    copies to mutation operators, so parent chromosomes are not accidentally
    changed. Bit-flip is for binary chromosomes, swap is for permutation
    chromosomes, and Gaussian mutation is for float chromosomes.

    Two levels of probability:
      - chromosome level: the GeneticAlgorithm (mutation_rate) decides
        whether `mutate` is called on a child at all;
      - gene level: BitFlipMutation and GaussianMutation then change each
        gene independently with probability `gene_rate` (default 1 / length,
        i.e. one gene on average). A permutation cannot be mutated gene by
        gene, so SwapMutation always performs exactly one swap.
"""

from abc import ABC, abstractmethod
import random

from GA_toolbox.chromosomes import (
    Chromosome,
    BinaryChromosome,
    FloatChromosome,
    PermutationChromosome,
)


def _validate_probability(value, name):
    """None is allowed (meaning: use the default 1 / length)."""
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not 0 < value <= 1:
        raise ValueError(f"{name} must be in (0, 1]")


class Mutation(ABC):
    SUPPORTED: tuple = (Chromosome,)

    def mutate(self, chromosome: Chromosome) -> Chromosome:
        """Mutate `chromosome` in place (through set_genes) and return it."""
        self._validate_chromosome(chromosome)
        chromosome.set_genes(self._mutate_genes(chromosome))
        return chromosome

    def __call__(self, chromosome: Chromosome) -> Chromosome:
        return self.mutate(chromosome)

    @abstractmethod
    def _mutate_genes(self, chromosome: Chromosome) -> list:
        """Return a NEW gene list; never modify chromosome.genes here."""
        ...

    def _validate_chromosome(self, chromosome) -> None:
        if not isinstance(chromosome, Chromosome):
            raise TypeError("chromosome must be a Chromosome instance")
        if not isinstance(chromosome, self.SUPPORTED):
            names = " or ".join(cls.__name__ for cls in self.SUPPORTED)
            raise TypeError(
                f"{type(self).__name__} only supports {names}, "
                f"got {type(chromosome).__name__}"
            )
        if len(chromosome) == 0:
            raise ValueError("chromosome has no genes (randomize or set them first)")


class BitFlipMutation(Mutation):
    """Flip each bit independently with probability `gene_rate`."""

    SUPPORTED = (BinaryChromosome,)

    def __init__(self, gene_rate: float | None = None):
        _validate_probability(gene_rate, "gene_rate")
        self.gene_rate = gene_rate

    def _mutate_genes(self, chromosome: Chromosome) -> list:
        rate = self.gene_rate if self.gene_rate is not None else 1 / len(chromosome)
        return [1 - g if random.random() < rate else g for g in chromosome.genes]


class SwapMutation(Mutation):
    """Swap two randomly chosen positions (keeps a permutation valid)."""

    SUPPORTED = (PermutationChromosome,)

    def _mutate_genes(self, chromosome: Chromosome) -> list:
        genes = chromosome.genes.copy()
        if len(genes) >= 2:
            i, j = random.sample(range(len(genes)), 2)
            genes[i], genes[j] = genes[j], genes[i]
        return genes


class UniformMutation(Mutation):
    """Move each gene in a random direction with probability `gene_rate`."""

    SUPPORTED = (FloatChromosome,)

    def __init__(self, gene_rate: float | None = None):
        _validate_probability(gene_rate, "gene_rate")
        self.gene_rate = gene_rate

    def _mutate_genes(self, chromosome: FloatChromosome) -> list:
        rate = self.gene_rate if self.gene_rate is not None else 1 / len(chromosome)
        new_genes = []

        for gene, (low, high) in zip(chromosome.genes, chromosome.bounds):
            if random.random() < rate:
                if random.random() < 0.5:
                    gene -= random.uniform(0, gene - low)
                else:
                    gene += random.uniform(0, high - gene)

            new_genes.append(gene)

        return new_genes