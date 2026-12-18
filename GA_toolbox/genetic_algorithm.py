"""Genetic algorithm engine that coordinates toolbox chromosomes and operators."""

import math
import random
from collections.abc import Callable

from GA_toolbox.GA_hyperparameters import GAHyperparameters
from GA_toolbox.chromosomes import Chromosome


class GeneticAlgorithm:
    """Run a genetic algorithm using user-provided problems and operators.

    ``chromosome_maker`` must return a new, unrandomized chromosome each time.
    ``user_fitness_function`` returns the raw objective value, and
    ``user_feasibility_function`` returns a non-negative violation value
    (zero means feasible). Fitness is penalized according to the configured
    objective direction and ``penalty_weight``.

    Selection and replacement must agree on their ``maximize`` setting.
    The supplied operators are responsible for supporting the chromosome
    type returned by ``chromosome_maker``.

    ``run()`` returns a copy of the best chromosome found. The final
    population, best chromosome, and best-so-far fitness history are also
    available as ``population``, ``best_chromosome``, and ``best_history``.
    """

    def __init__(
        self,
        *,
        chromosome_maker: Callable[[], Chromosome],
        selection,
        crossover,
        mutation,
        replacement,
        user_feasibility_function: Callable[[Chromosome], int | float],
        user_fitness_function: Callable[[Chromosome], int | float],
        config: GAHyperparameters | None = None,
    ) -> None:
        self.chromosome_maker = chromosome_maker
        self.selection = selection
        self.crossover = crossover
        self.mutation = mutation
        self.replacement = replacement
        self.user_feasibility_function = user_feasibility_function
        self.user_fitness_function = user_fitness_function
        self.config = config if config is not None else GAHyperparameters()

        self._validate_interface()
        self._validate_config()

        selection_direction = getattr(self.selection, "maximize", True)
        replacement_direction = getattr(self.replacement, "maximize", True)
        if not isinstance(selection_direction, bool):
            raise TypeError("selection.maximize must be a bool")
        if not isinstance(replacement_direction, bool):
            raise TypeError("replacement.maximize must be a bool")
        if selection_direction != replacement_direction:
            raise ValueError("selection and replacement must use the same fitness direction")
        self.maximize = selection_direction
        self.population: list[Chromosome] = []
        self.best_chromosome: Chromosome | None = None
        self.best_history: list[float] = []
        # print(f"GeneticAlgorithm initialized with config: {self.config}")

    def _validate_interface(self) -> None:
        required_callables = {
            "chromosome_maker": self.chromosome_maker,
            "user_feasibility_function": self.user_feasibility_function,
            "user_fitness_function": self.user_fitness_function,
            "selection.select": getattr(self.selection, "select", None),
            "crossover.crossover": getattr(self.crossover, "crossover", None),
            "mutation.mutate": getattr(self.mutation, "mutate", None),
            "replacement.replace": getattr(self.replacement, "replace", None),
        }
        for name, value in required_callables.items():
            if not callable(value):
                raise TypeError(f"{name} must be callable")

    def _validate_config(self) -> None:
        if not isinstance(self.config, GAHyperparameters):
            raise TypeError("config must be a GAHyperparameters instance")

        population_size = self.config.population_size
        if isinstance(population_size, bool) or not isinstance(population_size, int):
            raise TypeError("config.population_size must be an int")
        if population_size < 1:
            raise ValueError("config.population_size must be at least 1")

        generations = self.config.generations
        if isinstance(generations, bool) or not isinstance(generations, int):
            raise TypeError("config.generations must be an int")
        if generations < 0:
            raise ValueError("config.generations cannot be negative")

        self._validate_probability(self.config.crossover_rate, "crossover_rate")
        self._validate_probability(self.config.mutation_rate, "mutation_rate")

        elite_count = self.config.elite_count
        if isinstance(elite_count, bool) or not isinstance(elite_count, int):
            raise TypeError("config.elite_count must be an int")
        if elite_count < 0:
            raise ValueError("config.elite_count cannot be negative")
        if elite_count > population_size:
            raise ValueError("config.elite_count cannot exceed population_size")
        replacement_elite_count = getattr(self.replacement, "elite_count", None)
        if (
            replacement_elite_count is not None
            and replacement_elite_count != elite_count
        ):
            raise ValueError("config.elite_count must match replacement.elite_count")

        penalty_weight = self._finite_number(self.config.penalty_weight, "penalty_weight")
        if penalty_weight < 0:
            raise ValueError("config.penalty_weight cannot be negative")

    @staticmethod
    def _validate_probability(value: object, name: str) -> None:
        probability = GeneticAlgorithm._finite_number(value, name)
        if not 0 <= probability <= 1:
            raise ValueError(f"config.{name} must be between 0 and 1")

    @staticmethod
    def _finite_number(value: object, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number")
        try:
            number = float(value)
        except OverflowError as error:
            raise ValueError(f"{name} must be finite") from error
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite")
        return number

    def _chromosome_signature(self, chromosome: Chromosome) -> tuple:
        bounds = getattr(chromosome, "bounds", None)
        return (
            type(chromosome),
            len(chromosome),
            tuple(bounds) if bounds is not None else None,
            getattr(chromosome, "lower_value", None),
            getattr(chromosome, "higher_value", None),
        )

    def _require_compatible(
        self,
        chromosome: object,
        signature: tuple,
        context: str,
    ) -> Chromosome:
        if not isinstance(chromosome, Chromosome):
            raise TypeError(f"{context} must be a Chromosome instance")
        if self._chromosome_signature(chromosome) != signature:
            raise TypeError(f"{context} is incompatible with the population chromosome type")
        return chromosome

    def _validate_evaluated_population(
        self,
        population: object,
        expected_size: int,
        signature: tuple,
        context: str,
    ) -> list[Chromosome]:
        if not isinstance(population, list):
            raise TypeError(f"{context} must return a list")
        if len(population) != expected_size:
            raise ValueError(f"{context} must contain exactly {expected_size} chromosomes")

        validated = []
        for index, chromosome in enumerate(population):
            item = self._require_compatible(
                chromosome,
                signature,
                f"{context}[{index}]",
            )
            self._finite_number(item.fitness, f"{context}[{index}].fitness")
            violation = self._finite_number(
                item.violation,
                f"{context}[{index}].violation",
            )
            if violation < 0:
                raise ValueError(f"{context}[{index}].violation cannot be negative")
            validated.append(item)
        return validated

    def evaluate(self, chromosome: Chromosome) -> Chromosome:
        """Evaluate one chromosome and store its violation and penalized fitness."""
        self._validate_config()
        if not isinstance(chromosome, Chromosome):
            raise TypeError("chromosome must be a Chromosome instance")

        violation = self._finite_number(
            self.user_feasibility_function(chromosome),
            "feasibility function result",
        )
        if violation < 0:
            raise ValueError("feasibility function result cannot be negative")

        raw_fitness = self._finite_number(
            self.user_fitness_function(chromosome),
            "fitness function result",
        )
        penalty = self.config.penalty_weight * violation
        fitness = raw_fitness - penalty if self.maximize else raw_fitness + penalty
        if not math.isfinite(fitness):
            raise ValueError("penalized fitness must be finite")

        setattr(chromosome, "violation", violation)
        setattr(chromosome, "fitness", fitness)
        return chromosome

    def initialize_population(self) -> list[Chromosome]:
        """Create, randomize, and evaluate the initial population."""
        self._validate_config()
        population = []
        seen_ids = set()
        signature = None

        for index in range(self.config.population_size):
            chromosome = self.chromosome_maker()
            if not isinstance(chromosome, Chromosome):
                raise TypeError("chromosome_maker must return a Chromosome instance")
            if id(chromosome) in seen_ids:
                raise ValueError("chromosome_maker must return a new instance on every call")
            seen_ids.add(id(chromosome))

            chromosome.randomize()
            current_signature = self._chromosome_signature(chromosome)
            if signature is None:
                signature = current_signature
            elif current_signature != signature:
                raise TypeError(
                    f"chromosome_maker returned an incompatible chromosome at index {index}"
                )
            population.append(self.evaluate(chromosome))

        self.population = population
        self.best_chromosome = None
        self.best_history = []
        self._remember_best(population)
        if self.best_chromosome is None or self.best_chromosome.fitness is None:
            raise RuntimeError("failed to identify a best chromosome in the initial population")
        self.best_history.append(self.best_chromosome.fitness)
        # print(f"Initial best fitness: {self.best_chromosome.fitness}")
        # print(f"population size: {len(population)}")
        # for i, chromosome in enumerate(population):
        #     print(f"Chromosome {i}: genes={chromosome.genes}, fitness={chromosome.fitness}, violation={chromosome.violation}")
        return list(population)

    def _is_better(self, candidate: Chromosome, incumbent: Chromosome) -> bool:
        if candidate.fitness is None or incumbent.fitness is None:
            raise ValueError("chromosomes must be evaluated before comparison")
        if self.maximize:
            return candidate.fitness > incumbent.fitness
        return candidate.fitness < incumbent.fitness

    def _remember_best(self, candidates: list[Chromosome]) -> None:
        if not candidates:
            return
        generation_best = candidates[0]
        for candidate in candidates[1:]:
            if self._is_better(candidate, generation_best):
                generation_best = candidate

        if (
            self.best_chromosome is None
            or self._is_better(generation_best, self.best_chromosome)
        ):
            self.best_chromosome = generation_best.copy()

    def _select_parents(self, count: int) -> list[Chromosome]:
        parents = self.selection.select(self.population, count)
        if not isinstance(parents, list):
            raise TypeError("selection.select must return a list")
        if len(parents) != count:
            raise ValueError(f"selection.select must return exactly {count} parents")

        signature = self._chromosome_signature(self.population[0])
        population_ids = {id(chromosome) for chromosome in self.population}
        validated = []
        for index, parent in enumerate(parents):
            item = self._require_compatible(parent, signature, f"selected parent {index}")
            if id(item) not in population_ids:
                raise ValueError("selection.select must return chromosomes from the population")
            if item.fitness is None:
                raise ValueError("selection.select returned an unevaluated chromosome")
            validated.append(item)
        return validated

    def _make_child_pair(
        self,
        parent1: Chromosome,
        parent2: Chromosome,
        signature: tuple,
    ) -> tuple[Chromosome, Chromosome]:
        if random.random() < self.config.crossover_rate:
            children = self.crossover.crossover(parent1, parent2)
            if not isinstance(children, (tuple, list)) or len(children) != 2:
                raise TypeError("crossover.crossover must return exactly two children")
            child1 = self._require_compatible(children[0], signature, "first crossover child")
            child2 = self._require_compatible(children[1], signature, "second crossover child")
        else:
            child1, child2 = parent1, parent2

        # Always isolate offspring from parents and from operator-owned objects.
        return child1.copy(), child2.copy()

    def _mutate_and_evaluate(
        self,
        chromosome: Chromosome,
        signature: tuple,
    ) -> Chromosome:
        child = chromosome
        if random.random() < self.config.mutation_rate:
            child = self.mutation.mutate(child)
            child = self._require_compatible(child, signature, "mutation result")
        return self.evaluate(child)

    def run(self) -> Chromosome:
        """Run the configured number of generations and return the best solution."""
        self._validate_config()
        self.population = self.initialize_population()

        signature = self._chromosome_signature(self.population[0])
        for _ in range(self.config.generations):
            parent_count = self.config.population_size
            if parent_count % 2:
                parent_count += 1
            parents = self._select_parents(parent_count)

            offspring = []
            for index in range(0, parent_count, 2):
                child1, child2 = self._make_child_pair(
                    parents[index],
                    parents[index + 1],
                    signature,
                )
                offspring.append(self._mutate_and_evaluate(child1, signature))
                offspring.append(self._mutate_and_evaluate(child2, signature))
            offspring = offspring[: self.config.population_size]

            self._remember_best(offspring)
            next_population = self.replacement.replace(self.population, offspring)
            self.population = self._validate_evaluated_population(
                next_population,
                self.config.population_size,
                signature,
                "replacement result",
            )
            self._remember_best(self.population)
            if self.best_chromosome is None or self.best_chromosome.fitness is None:
                raise RuntimeError("failed to track the best chromosome")
            self.best_history.append(self.best_chromosome.fitness)

        if self.best_chromosome is None:
            raise RuntimeError("the genetic algorithm completed without a best chromosome")
        return self.best_chromosome.copy()
