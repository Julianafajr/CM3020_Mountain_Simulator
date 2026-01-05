"""
Mountain Climbing Genetic Algorithm
====================================
This script evolves creatures to climb a Gaussian mountain using a genetic algorithm.
The fitness function rewards creatures that achieve greater heights on the mountain.

Author: [Student Name]
Course: CM3020 Artificial Intelligence
Assignment: Mid-term Coursework Part B

Usage:
    python mountain_ga.py --pop_size 20 --generations 50 --gene_count 4
"""

import argparse
import numpy as np
import os
import sys
import time
import json
from datetime import datetime

# Local imports
import population
import genome
import creature
from mountain_simulation import MountainSimulation, ThreadedMountainSim, calculate_mountain_fitness


class MountainGAExperiment:
    """
    Genetic Algorithm experiment for evolving mountain-climbing creatures.
    
    This class handles the complete GA workflow:
    - Population initialization
    - Fitness evaluation using mountain simulation
    - Selection, crossover, and mutation
    - Elitism to preserve best solutions
    - Logging and statistics collection
    """
    
    def __init__(self, pop_size=20, gene_count=4, mutation_rate=0.1, 
                 shrink_rate=0.25, grow_rate=0.1, iterations=2400,
                 use_threading=False, pool_size=4, output_dir="results"):
        """
        Initialize the GA experiment.
        
        Args:
            pop_size: Number of creatures in the population
            gene_count: Number of genes per creature (affects complexity)
            mutation_rate: Probability of point mutation
            shrink_rate: Probability of removing a gene
            grow_rate: Probability of adding a new gene
            iterations: Physics simulation steps (2400 = 10 seconds at 240fps)
            use_threading: Whether to use multi-threaded simulation
            pool_size: Number of parallel simulations if threading enabled
            output_dir: Directory to save results
        """
        self.pop_size = pop_size
        self.gene_count = gene_count
        self.mutation_rate = mutation_rate
        self.shrink_rate = shrink_rate
        self.grow_rate = grow_rate
        self.iterations = iterations
        self.use_threading = use_threading
        self.pool_size = pool_size
        self.output_dir = output_dir
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize population
        self.pop = population.Population(pop_size=pop_size, gene_count=gene_count)
        
        # Ensure all creatures have height tracking attributes
        for cr in self.pop.creatures:
            cr.max_height = 0.0
            cr.positions_history = []
        
        # Initialize simulation
        if use_threading:
            self.sim = ThreadedMountainSim(pool_size=pool_size)
        else:
            self.sim = MountainSimulation(sim_id=0)
        
        # Statistics tracking
        self.generation_stats = []
        self.best_creature_dna = None
        self.best_fitness_ever = 0
    
    def evaluate_population(self):
        """
        Evaluate all creatures in the population using the mountain simulation.
        
        Returns:
            List of fitness scores for all creatures
        """
        if self.use_threading:
            self.sim.eval_population(self.pop, self.iterations)
        else:
            for cr in self.pop.creatures:
                self.sim.run_creature(cr, self.iterations)
        
        # Calculate fitness for each creature
        fitnesses = []
        for cr in self.pop.creatures:
            fitness = calculate_mountain_fitness(cr)
            fitnesses.append(fitness)
        
        return fitnesses
    
    def select_parents(self, fitnesses):
        """
        Select two parents using fitness-proportionate selection.
        
        Args:
            fitnesses: List of fitness scores
            
        Returns:
            Tuple of (parent1_index, parent2_index)
        """
        fit_map = population.Population.get_fitness_map(fitnesses)
        p1_ind = population.Population.select_parent(fit_map)
        p2_ind = population.Population.select_parent(fit_map)
        return p1_ind, p2_ind
    
    def create_offspring(self, parent1, parent2):
        """
        Create a new creature through crossover and mutation.
        
        Args:
            parent1: First parent creature
            parent2: Second parent creature
            
        Returns:
            New creature with combined and mutated DNA
        """
        # Crossover
        new_dna = genome.Genome.crossover(parent1.dna, parent2.dna)
        
        # Mutations
        new_dna = genome.Genome.point_mutate(new_dna, rate=self.mutation_rate, amount=0.25)
        new_dna = genome.Genome.shrink_mutate(new_dna, rate=self.shrink_rate)
        new_dna = genome.Genome.grow_mutate(new_dna, rate=self.grow_rate)
        
        # Create new creature with mutated DNA
        new_creature = creature.Creature(1)
        new_creature.update_dna(new_dna)
        
        return new_creature
    
    def run_generation(self, generation_num, fitnesses):
        """
        Run one generation of the GA.
        
        Args:
            generation_num: Current generation number
            fitnesses: Fitness scores from evaluation
            
        Returns:
            Statistics dictionary for this generation
        """
        # Calculate statistics
        max_fit = np.max(fitnesses)
        mean_fit = np.mean(fitnesses)
        min_fit = np.min(fitnesses)
        std_fit = np.std(fitnesses)
        
        # Get link counts
        links = [len(cr.get_expanded_links()) for cr in self.pop.creatures]
        mean_links = np.mean(links)
        
        # Get height statistics
        heights = [cr.max_height for cr in self.pop.creatures]
        max_height = np.max(heights)
        mean_height = np.mean(heights)
        
        stats = {
            'generation': generation_num,
            'max_fitness': float(max_fit),
            'mean_fitness': float(mean_fit),
            'min_fitness': float(min_fit),
            'std_fitness': float(std_fit),
            'max_height': float(max_height),
            'mean_height': float(mean_height),
            'mean_links': float(mean_links),
            'max_links': int(np.max(links))
        }
        
        # Print progress
        print(f"Gen {generation_num:4d} | "
              f"Max Fit: {max_fit:7.3f} | Mean Fit: {mean_fit:7.3f} | "
              f"Max Height: {max_height:5.2f} | Mean Links: {mean_links:.1f}")
        
        # Save best creature if it's the best ever
        if max_fit > self.best_fitness_ever:
            self.best_fitness_ever = max_fit
            for cr in self.pop.creatures:
                if calculate_mountain_fitness(cr) == max_fit:
                    self.best_creature_dna = cr.dna.copy()
                    # Save to file
                    filename = os.path.join(self.output_dir, f"best_gen{generation_num}.csv")
                    genome.Genome.to_csv(cr.dna, filename)
                    break
        
        # Create next generation
        new_creatures = []
        
        for i in range(len(self.pop.creatures)):
            p1_ind, p2_ind = self.select_parents(fitnesses)
            parent1 = self.pop.creatures[p1_ind]
            parent2 = self.pop.creatures[p2_ind]
            offspring = self.create_offspring(parent1, parent2)
            new_creatures.append(offspring)
        
        # Elitism: preserve the best creature
        for cr in self.pop.creatures:
            if calculate_mountain_fitness(cr) == max_fit:
                elite = creature.Creature(1)
                elite.update_dna(cr.dna.copy())
                new_creatures[0] = elite
                break
        
        self.pop.creatures = new_creatures
        
        return stats
    
    def run(self, num_generations=100, save_interval=10):
        """
        Run the complete genetic algorithm experiment.
        
        Args:
            num_generations: Number of generations to evolve
            save_interval: How often to save checkpoint files
            
        Returns:
            List of generation statistics
        """
        print("=" * 70)
        print("MOUNTAIN CLIMBING GENETIC ALGORITHM")
        print("=" * 70)
        print(f"Population Size: {self.pop_size}")
        print(f"Gene Count: {self.gene_count}")
        print(f"Mutation Rate: {self.mutation_rate}")
        print(f"Generations: {num_generations}")
        print("=" * 70)
        
        start_time = time.time()
        
        for gen in range(num_generations):
            # Evaluate population
            fitnesses = self.evaluate_population()
            
            # Run generation (selection, crossover, mutation)
            stats = self.run_generation(gen, fitnesses)
            self.generation_stats.append(stats)
            
            # Periodic saves
            if (gen + 1) % save_interval == 0:
                self.save_results(f"checkpoint_gen{gen+1}")
        
        elapsed_time = time.time() - start_time
        
        print("=" * 70)
        print(f"Evolution complete! Time: {elapsed_time:.1f} seconds")
        print(f"Best fitness achieved: {self.best_fitness_ever:.3f}")
        print("=" * 70)
        
        # Save final results
        self.save_results("final")
        
        return self.generation_stats
    
    def save_results(self, suffix=""):
        """
        Save experiment results to files.
        
        Args:
            suffix: Suffix to add to filenames
        """
        # Save statistics as JSON
        stats_file = os.path.join(self.output_dir, f"stats_{suffix}.json")
        with open(stats_file, 'w') as f:
            json.dump({
                'parameters': {
                    'pop_size': self.pop_size,
                    'gene_count': self.gene_count,
                    'mutation_rate': self.mutation_rate,
                    'shrink_rate': self.shrink_rate,
                    'grow_rate': self.grow_rate,
                    'iterations': self.iterations
                },
                'statistics': self.generation_stats
            }, f, indent=2)
        
        # Save best DNA
        if self.best_creature_dna is not None:
            dna_file = os.path.join(self.output_dir, f"best_dna_{suffix}.csv")
            genome.Genome.to_csv(self.best_creature_dna, dna_file)
        
        print(f"Results saved to {self.output_dir}/")


def main():
    """Main entry point for the mountain climbing GA."""
    parser = argparse.ArgumentParser(description='Mountain Climbing Genetic Algorithm')
    
    parser.add_argument('--pop_size', type=int, default=20,
                        help='Population size (default: 20)')
    parser.add_argument('--gene_count', type=int, default=4,
                        help='Number of genes per creature (default: 4)')
    parser.add_argument('--generations', type=int, default=50,
                        help='Number of generations (default: 50)')
    parser.add_argument('--mutation_rate', type=float, default=0.1,
                        help='Point mutation rate (default: 0.1)')
    parser.add_argument('--shrink_rate', type=float, default=0.25,
                        help='Gene removal rate (default: 0.25)')
    parser.add_argument('--grow_rate', type=float, default=0.1,
                        help='Gene addition rate (default: 0.1)')
    parser.add_argument('--iterations', type=int, default=2400,
                        help='Simulation steps per creature (default: 2400)')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Output directory for results (default: results)')
    parser.add_argument('--threaded', action='store_true',
                        help='Use multi-threaded simulation')
    parser.add_argument('--pool_size', type=int, default=4,
                        help='Thread pool size (default: 4)')
    
    args = parser.parse_args()
    
    # Create experiment
    experiment = MountainGAExperiment(
        pop_size=args.pop_size,
        gene_count=args.gene_count,
        mutation_rate=args.mutation_rate,
        shrink_rate=args.shrink_rate,
        grow_rate=args.grow_rate,
        iterations=args.iterations,
        use_threading=args.threaded,
        pool_size=args.pool_size,
        output_dir=args.output_dir
    )
    
    # Run evolution
    stats = experiment.run(num_generations=args.generations)
    
    print("\nExperiment complete! Check the results folder for output files.")


if __name__ == "__main__":
    main()

