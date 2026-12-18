from abc import ABC, abstractmethod
import copy
import random


class Chromosome(ABC):
    def __init__(self):
        self.genes = []
        self.fitness = None
        self.violation = None

    @abstractmethod
    def _validate_genes(self, genes: list) -> None:
        ...

    @abstractmethod
    def randomize(self) -> None:
        ...

    def set_genes(self, genes: list) -> None:
        if not isinstance(genes, list):
            raise TypeError("genes must be a list")
        self._validate_genes(genes)
        self.genes = genes.copy()
        self.invalidate_fitness()

    def copy(self) -> "Chromosome":
        return copy.deepcopy(self)

    def __len__(self) -> int:
        return len(self.genes)

    def invalidate_fitness(self) -> None:
        self.fitness = None
        self.violation = None



class BinaryChromosome(Chromosome):
    def __init__(self, length, genes=None):
        super().__init__()

        if not isinstance(length, int) or isinstance(length, bool):
            raise TypeError("length must be an int")
        if length < 1:
            raise ValueError("length must be at least 1")

        
        self.length = length

        if genes is not None:
            self.set_genes(genes)

    def _validate_genes(self, genes: list) -> None:
        if len(genes) != self.length:
            raise ValueError("genes must have exactly length elements")
        if not all(isinstance(g, int) and not isinstance(g, bool) and g in (0, 1)
                   for g in genes):
            raise ValueError("binary genes must be integers 0 or 1")

    def randomize(self) -> None:
        self.set_genes([random.randint(0, 1) for _ in range(self.length)])



class PermutationChromosome(Chromosome):
    def __init__(self, lower_value, higher_value, length=None, genes=None):
        super().__init__()

        for name, value in [("lower_value", lower_value), ("higher_value", higher_value)]:
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
        if lower_value > higher_value:
            raise ValueError("lower_value must be <= higher_value")

        num_values = higher_value - lower_value + 1
        if length is None:
            length = num_values
        if isinstance(length, bool) or not isinstance(length, int):
            raise TypeError("length must be an int")
        if length < 1 or length > num_values:
            raise ValueError("length must be between 1 and the number of values in the range")

        
        self.lower_value = lower_value
        self.higher_value = higher_value
        self.length = length

        if genes is not None:
            self.set_genes(genes)

    def _validate_genes(self, genes: list) -> None:
        if len(genes) != self.length:
            raise ValueError("genes must have exactly length elements")
        if not all(isinstance(g, int) and not isinstance(g, bool)
                   and self.lower_value <= g <= self.higher_value for g in genes):
            raise ValueError("permutation genes must be ints inside the range")
        if len(set(genes)) != len(genes):
            raise ValueError("permutation genes must be unique")

    def randomize(self) -> None:
        self.set_genes(random.sample(range(self.lower_value, self.higher_value + 1), self.length))



def _validate_bounds(bounds, *, allow_float=False):
    if not isinstance(bounds, list) or len(bounds) == 0:
        raise TypeError("bounds must be a non-empty list of (low, high) tuples")

    allowed_types = (int, float) if allow_float else (int,)
    type_name = "numbers" if allow_float else "ints"

    for b in bounds:
        if not isinstance(b, tuple) or len(b) != 2:
            raise TypeError(
                "each bound must be a tuple of two numbers"
                if allow_float
                else "each bound must be a tuple of two ints"
            )

        for value in b:
            if isinstance(value, bool) or not isinstance(value, allowed_types):
                raise TypeError(f"bound values must be {type_name}")

        low, high = b

        if low > high:
            raise ValueError("each bound must have low <= high")

    return bounds


def _validate_gene_count(genes, expected_length):
    if len(genes) != expected_length:
        raise ValueError("genes must have exactly one value per bound")


def _validate_bounded_genes(genes, bounds, *, allow_float=False):
    allowed_types = (int, float) if allow_float else (int,)
    type_name = "numbers" if allow_float else "integers"

    for gene, (low, high) in zip(genes, bounds):
        if isinstance(gene, bool) or not isinstance(gene, allowed_types):
            raise TypeError(f"genes must be {type_name}")

        if not low <= gene <= high:
            raise ValueError("each gene must be inside its bounds")



class IntegerChromosome(Chromosome):
    def __init__(self, bounds, genes=None):
        super().__init__()

        _validate_bounds(bounds)

        
        self.bounds = bounds.copy()
        self.length = len(bounds)

        if genes is not None:
            self.set_genes(genes)

    def _validate_genes(self, genes: list) -> None:
        _validate_gene_count(genes, self.length)
        _validate_bounded_genes(genes, self.bounds)

    def randomize(self) -> None:
        self.set_genes([random.randint(low, high) for low, high in self.bounds])



class FloatChromosome(Chromosome):
    def __init__(self, bounds, genes=None):
        super().__init__()

        _validate_bounds(bounds, allow_float=True)

        
        self.bounds = bounds.copy()
        self.length = len(bounds)

        if genes is not None:
            self.set_genes(genes)

    def _validate_genes(self, genes: list) -> None:
        _validate_gene_count(genes, self.length)
        _validate_bounded_genes(genes, self.bounds, allow_float=True)

    def randomize(self) -> None:
        self.set_genes([random.uniform(low, high) for low, high in self.bounds])