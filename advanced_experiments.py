"""
Advanced Encoding Experiments for Mountain Climbing GA
=======================================================
This module implements advanced experiments with modified genetic encoding schemes.

Author: [Student Name]
Course: CM3020 Artificial Intelligence
Assignment: Mid-term Coursework Part B - Advanced Criteria

Experiments included:
1. Motor Control Only Evolution - Fixed body structure, evolve only motor parameters
2. Limited Body Evolution - Evolve only leg designs while fixing the core
3. Different Shape Encodings - Experiment with different link shapes
4. Modified Mutation Operators - Custom mutation strategies
"""

import os
import json
import numpy as np
import copy
from datetime import datetime

import genome
import creature
import population
from mountain_simulation import MountainSimulation, calculate_mountain_fitness


class MotorOnlyCreature(creature.Creature):
    """
    A creature where only motor control parameters can evolve.
    The body structure (links) is fixed at initialization.
    """
    
    def __init__(self, gene_count, fixed_body_dna=None):
        """
        Initialize with a fixed body structure.
        
        Args:
            gene_count: Number of genes (only motor params will evolve)
            fixed_body_dna: Pre-defined body DNA (if None, generates random)
        """
        super().__init__(gene_count)
        
        if fixed_body_dna is not None:
            self.dna = copy.deepcopy(fixed_body_dna)
        
        self.fixed_body_dna = copy.deepcopy(self.dna)
    
    def update_dna(self, new_dna):
        """
        Update DNA but only allow motor parameter changes.
        Body structure genes remain fixed.
        """
        spec = genome.Genome.get_gene_spec()
        
        # Motor control genes indices
        motor_indices = [
            spec['control-waveform']['ind'],
            spec['control-amp']['ind'],
            spec['control-freq']['ind']
        ]
        
        # Copy new motor parameters while keeping body fixed
        updated_dna = copy.deepcopy(self.fixed_body_dna)
        
        for i, gene in enumerate(updated_dna):
            if i < len(new_dna):
                for motor_idx in motor_indices:
                    if motor_idx < len(gene) and motor_idx < len(new_dna[i]):
                        gene[motor_idx] = new_dna[i][motor_idx]
        
        # Call parent update
        self.dna = updated_dna
        self.flat_links = None
        self.exp_links = None
        self.motors = None
        self.start_position = None
        self.last_position = None
        self.max_height = 0.0
        self.positions_history = []


class LegOnlyCreature(creature.Creature):
    """
    A creature where only leg-related genes can evolve.
    The core body (first gene) remains fixed.
    """
    
    def __init__(self, gene_count, fixed_core_gene=None):
        """
        Initialize with a fixed core body.
        
        Args:
            gene_count: Number of genes
            fixed_core_gene: Pre-defined core gene (if None, generates random)
        """
        super().__init__(gene_count)
        
        if fixed_core_gene is not None:
            self.dna[0] = copy.deepcopy(fixed_core_gene)
        
        self.fixed_core_gene = copy.deepcopy(self.dna[0])
    
    def update_dna(self, new_dna):
        """
        Update DNA but keep the core (first gene) fixed.
        """
        updated_dna = copy.deepcopy(new_dna)
        
        # Ensure first gene stays fixed
        if len(updated_dna) > 0:
            updated_dna[0] = copy.deepcopy(self.fixed_core_gene)
        
        # Call parent's base update logic
        self.dna = updated_dna
        self.flat_links = None
        self.exp_links = None
        self.motors = None
        self.start_position = None
        self.last_position = None
        self.max_height = 0.0
        self.positions_history = []


class EnhancedGenome:
    """
    Extended genome operations with additional mutation strategies.
    """
    
    @staticmethod
    def motor_only_mutate(dna, rate, amount=0.25):
        """
        Mutate only motor control parameters.
        
        Args:
            dna: The genome to mutate
            rate: Mutation probability per motor gene
            amount: Maximum mutation amount
            
        Returns:
            Mutated genome (copy)
        """
        spec = genome.Genome.get_gene_spec()
        motor_indices = [
            spec['control-waveform']['ind'],
            spec['control-amp']['ind'],
            spec['control-freq']['ind']
        ]
        
        new_dna = copy.deepcopy(dna)
        
        for gene in new_dna:
            for motor_idx in motor_indices:
                if motor_idx < len(gene) and np.random.random() < rate:
                    gene[motor_idx] += np.random.uniform(-amount, amount)
                    gene[motor_idx] = np.clip(gene[motor_idx], 0, 0.9999)
        
        return new_dna
    
    @staticmethod
    def structure_only_mutate(dna, rate, amount=0.1):
        """
        Mutate only body structure parameters (not motor controls).
        
        Args:
            dna: The genome to mutate
            rate: Mutation probability per structure gene
            amount: Maximum mutation amount
            
        Returns:
            Mutated genome (copy)
        """
        spec = genome.Genome.get_gene_spec()
        motor_indices = {
            spec['control-waveform']['ind'],
            spec['control-amp']['ind'],
            spec['control-freq']['ind']
        }
        
        new_dna = copy.deepcopy(dna)
        
        for gene in new_dna:
            for i in range(len(gene)):
                if i not in motor_indices and np.random.random() < rate:
                    gene[i] += np.random.uniform(-amount, amount)
                    gene[i] = np.clip(gene[i], 0, 0.9999)
        
        return new_dna
    
    @staticmethod
    def adaptive_mutate(dna, base_rate, generation, max_generations):
        """
        Adaptive mutation rate that decreases over time.
        High exploration early, high exploitation later.
        
        Args:
            dna: The genome to mutate
            base_rate: Starting mutation rate
            generation: Current generation number
            max_generations: Total generations planned
            
        Returns:
            Mutated genome (copy)
        """
        # Decay rate over generations
        progress = generation / max_generations
        current_rate = base_rate * (1 - progress * 0.8)  # Keep at least 20% of original rate
        
        return genome.Genome.point_mutate(dna, rate=current_rate, amount=0.25)
    
    @staticmethod
    def gaussian_mutate(dna, rate, sigma=0.1):
        """
        Gaussian mutation instead of uniform.
        
        Args:
            dna: The genome to mutate
            rate: Mutation probability per gene
            sigma: Standard deviation of Gaussian noise
            
        Returns:
            Mutated genome (copy)
        """
        new_dna = copy.deepcopy(dna)
        
        for gene in new_dna:
            for i in range(len(gene)):
                if np.random.random() < rate:
                    gene[i] += np.random.normal(0, sigma)
                    gene[i] = np.clip(gene[i], 0, 0.9999)
        
        return new_dna


class AdvancedGAExperiment:
    """
    Runs advanced encoding experiments.
    """
    
    def __init__(self, output_dir="advanced_results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.sim = MountainSimulation(sim_id=0)
    
    def run_motor_only_experiment(self, pop_size=20, generations=30, iterations=2400):
        """
        Experiment 1: Evolve only motor control parameters with fixed body.
        
        This tests whether good climbing behavior can emerge from
        motor tuning alone without changing the physical structure.
        """
        print("\n" + "="*70)
        print("ADVANCED EXPERIMENT 1: Motor Control Only Evolution")
        print("="*70)
        
        output_dir = os.path.join(self.output_dir, "motor_only")
        os.makedirs(output_dir, exist_ok=True)
        
        # Create a single "good" body structure
        template_creature = creature.Creature(gene_count=4)
        fixed_body = template_creature.dna
        
        # Create population with fixed bodies
        creatures = []
        for _ in range(pop_size):
            cr = MotorOnlyCreature(gene_count=4, fixed_body_dna=fixed_body)
            # Randomize only motor parameters
            for gene in cr.dna:
                spec = genome.Genome.get_gene_spec()
                gene[spec['control-waveform']['ind']] = np.random.random()
                gene[spec['control-amp']['ind']] = np.random.random()
                gene[spec['control-freq']['ind']] = np.random.random()
            creatures.append(cr)
        
        stats = []
        best_fitness = 0
        
        for gen in range(generations):
            # Evaluate population
            for cr in creatures:
                self.sim.run_creature(cr, iterations)
            
            fitnesses = [calculate_mountain_fitness(cr) for cr in creatures]
            
            # Statistics
            max_fit = np.max(fitnesses)
            mean_fit = np.mean(fitnesses)
            heights = [cr.max_height for cr in creatures]
            
            stats.append({
                'generation': gen,
                'max_fitness': float(max_fit),
                'mean_fitness': float(mean_fit),
                'max_height': float(np.max(heights)),
                'mean_height': float(np.mean(heights)),
                'mean_links': float(np.mean([len(cr.get_expanded_links()) for cr in creatures])),
                'max_links': int(np.max([len(cr.get_expanded_links()) for cr in creatures]))
            })
            
            print(f"Gen {gen:4d} | Max Fit: {max_fit:7.3f} | Mean: {mean_fit:7.3f} | "
                  f"Max Height: {np.max(heights):.2f}")
            
            if max_fit > best_fitness:
                best_fitness = max_fit
                for cr in creatures:
                    if calculate_mountain_fitness(cr) == max_fit:
                        genome.Genome.to_csv(cr.dna, 
                            os.path.join(output_dir, f"best_motor_gen{gen}.csv"))
                        break
            
            # Selection and reproduction
            fit_map = population.Population.get_fitness_map(fitnesses)
            new_creatures = []
            
            for _ in range(pop_size):
                p1_ind = population.Population.select_parent(fit_map)
                p2_ind = population.Population.select_parent(fit_map)
                
                # Crossover motor parameters only
                new_dna = genome.Genome.crossover(creatures[p1_ind].dna, creatures[p2_ind].dna)
                # Motor-only mutation
                new_dna = EnhancedGenome.motor_only_mutate(new_dna, rate=0.2, amount=0.3)
                
                new_cr = MotorOnlyCreature(gene_count=4, fixed_body_dna=fixed_body)
                new_cr.update_dna(new_dna)
                new_creatures.append(new_cr)
            
            # Elitism
            max_idx = np.argmax(fitnesses)
            elite = MotorOnlyCreature(gene_count=4, fixed_body_dna=fixed_body)
            elite.update_dna(copy.deepcopy(creatures[max_idx].dna))
            new_creatures[0] = elite
            
            creatures = new_creatures
        
        # Save results
        with open(os.path.join(output_dir, "stats.json"), 'w') as f:
            json.dump({'experiment': 'motor_only', 'statistics': stats}, f, indent=2)
        
        return stats
    
    def run_leg_only_experiment(self, pop_size=20, generations=30, iterations=2400):
        """
        Experiment 2: Evolve only leg designs with fixed core body.
        
        This tests whether leg structure alone (with fixed core)
        can lead to effective climbing strategies.
        """
        print("\n" + "="*70)
        print("ADVANCED EXPERIMENT 2: Leg Design Only Evolution")
        print("="*70)
        
        output_dir = os.path.join(self.output_dir, "leg_only")
        os.makedirs(output_dir, exist_ok=True)
        
        # Create a fixed core gene (the body center)
        spec = genome.Genome.get_gene_spec()
        fixed_core = genome.Genome.get_random_gene(len(spec))
        # Make the core large and stable
        fixed_core[spec['link-length']['ind']] = 0.5
        fixed_core[spec['link-radius']['ind']] = 0.3
        fixed_core[spec['link-mass']['ind']] = 0.5
        
        # Create population
        creatures = []
        for _ in range(pop_size):
            cr = LegOnlyCreature(gene_count=5, fixed_core_gene=fixed_core)
            creatures.append(cr)
        
        stats = []
        best_fitness = 0
        
        for gen in range(generations):
            # Evaluate
            for cr in creatures:
                self.sim.run_creature(cr, iterations)
            
            fitnesses = [calculate_mountain_fitness(cr) for cr in creatures]
            
            # Statistics
            max_fit = np.max(fitnesses)
            mean_fit = np.mean(fitnesses)
            heights = [cr.max_height for cr in creatures]
            
            stats.append({
                'generation': gen,
                'max_fitness': float(max_fit),
                'mean_fitness': float(mean_fit),
                'max_height': float(np.max(heights)),
                'mean_height': float(np.mean(heights)),
                'mean_links': float(np.mean([len(cr.get_expanded_links()) for cr in creatures])),
                'max_links': int(np.max([len(cr.get_expanded_links()) for cr in creatures]))
            })
            
            print(f"Gen {gen:4d} | Max Fit: {max_fit:7.3f} | Mean: {mean_fit:7.3f} | "
                  f"Max Height: {np.max(heights):.2f}")
            
            if max_fit > best_fitness:
                best_fitness = max_fit
                for cr in creatures:
                    if calculate_mountain_fitness(cr) == max_fit:
                        genome.Genome.to_csv(cr.dna,
                            os.path.join(output_dir, f"best_leg_gen{gen}.csv"))
                        break
            
            # Selection and reproduction
            fit_map = population.Population.get_fitness_map(fitnesses)
            new_creatures = []
            
            for _ in range(pop_size):
                p1_ind = population.Population.select_parent(fit_map)
                p2_ind = population.Population.select_parent(fit_map)
                
                new_dna = genome.Genome.crossover(creatures[p1_ind].dna, creatures[p2_ind].dna)
                new_dna = genome.Genome.point_mutate(new_dna, rate=0.1, amount=0.25)
                new_dna = genome.Genome.shrink_mutate(new_dna, rate=0.1)
                new_dna = genome.Genome.grow_mutate(new_dna, rate=0.1)
                
                new_cr = LegOnlyCreature(gene_count=5, fixed_core_gene=fixed_core)
                new_cr.update_dna(new_dna)
                new_creatures.append(new_cr)
            
            # Elitism
            max_idx = np.argmax(fitnesses)
            elite = LegOnlyCreature(gene_count=5, fixed_core_gene=fixed_core)
            elite.update_dna(copy.deepcopy(creatures[max_idx].dna))
            new_creatures[0] = elite
            
            creatures = new_creatures
        
        # Save results
        with open(os.path.join(output_dir, "stats.json"), 'w') as f:
            json.dump({'experiment': 'leg_only', 'statistics': stats}, f, indent=2)
        
        return stats
    
    def run_adaptive_mutation_experiment(self, pop_size=20, generations=30, iterations=2400):
        """
        Experiment 3: Adaptive mutation rate that decreases over time.
        
        High exploration in early generations, high exploitation later.
        """
        print("\n" + "="*70)
        print("ADVANCED EXPERIMENT 3: Adaptive Mutation Rate")
        print("="*70)
        
        output_dir = os.path.join(self.output_dir, "adaptive_mutation")
        os.makedirs(output_dir, exist_ok=True)
        
        pop = population.Population(pop_size=pop_size, gene_count=4)
        for cr in pop.creatures:
            cr.max_height = 0.0
            cr.positions_history = []
        
        stats = []
        best_fitness = 0
        base_mutation_rate = 0.3  # High initial rate
        
        for gen in range(generations):
            # Evaluate
            for cr in pop.creatures:
                self.sim.run_creature(cr, iterations)
            
            fitnesses = [calculate_mountain_fitness(cr) for cr in pop.creatures]
            
            # Current mutation rate
            current_rate = base_mutation_rate * (1 - (gen / generations) * 0.8)
            
            # Statistics
            max_fit = np.max(fitnesses)
            mean_fit = np.mean(fitnesses)
            heights = [cr.max_height for cr in pop.creatures]
            
            stats.append({
                'generation': gen,
                'max_fitness': float(max_fit),
                'mean_fitness': float(mean_fit),
                'max_height': float(np.max(heights)),
                'mean_height': float(np.mean(heights)),
                'mutation_rate': float(current_rate),
                'mean_links': float(np.mean([len(cr.get_expanded_links()) for cr in pop.creatures])),
                'max_links': int(np.max([len(cr.get_expanded_links()) for cr in pop.creatures]))
            })
            
            print(f"Gen {gen:4d} | Max Fit: {max_fit:7.3f} | Mean: {mean_fit:7.3f} | "
                  f"Mut Rate: {current_rate:.3f}")
            
            if max_fit > best_fitness:
                best_fitness = max_fit
                for cr in pop.creatures:
                    if calculate_mountain_fitness(cr) == max_fit:
                        genome.Genome.to_csv(cr.dna,
                            os.path.join(output_dir, f"best_adaptive_gen{gen}.csv"))
                        break
            
            # Selection and reproduction with adaptive mutation
            fit_map = population.Population.get_fitness_map(fitnesses)
            new_creatures = []
            
            for _ in range(pop_size):
                p1_ind = population.Population.select_parent(fit_map)
                p2_ind = population.Population.select_parent(fit_map)
                
                new_dna = genome.Genome.crossover(
                    pop.creatures[p1_ind].dna, 
                    pop.creatures[p2_ind].dna
                )
                # Adaptive mutation
                new_dna = EnhancedGenome.adaptive_mutate(
                    new_dna, base_mutation_rate, gen, generations
                )
                new_dna = genome.Genome.shrink_mutate(new_dna, rate=0.25)
                new_dna = genome.Genome.grow_mutate(new_dna, rate=0.1)
                
                new_cr = creature.Creature(1)
                new_cr.update_dna(new_dna)
                new_creatures.append(new_cr)
            
            # Elitism
            max_idx = np.argmax(fitnesses)
            elite = creature.Creature(1)
            elite.update_dna(copy.deepcopy(pop.creatures[max_idx].dna))
            new_creatures[0] = elite
            
            pop.creatures = new_creatures
        
        # Save results
        with open(os.path.join(output_dir, "stats.json"), 'w') as f:
            json.dump({'experiment': 'adaptive_mutation', 'statistics': stats}, f, indent=2)
        
        return stats
    
    def run_all_advanced_experiments(self):
        """Run all advanced experiments and save comparison."""
        print("\n" + "#"*70)
        print("# RUNNING ALL ADVANCED ENCODING EXPERIMENTS")
        print("#"*70)
        
        results = {}
        
        # Experiment 1: Motor Only
        results['motor_only'] = self.run_motor_only_experiment()
        
        # Experiment 2: Leg Only
        results['leg_only'] = self.run_leg_only_experiment()
        
        # Experiment 3: Adaptive Mutation
        results['adaptive_mutation'] = self.run_adaptive_mutation_experiment()
        
        # Save combined summary
        summary = {}
        for exp_name, stats in results.items():
            summary[exp_name] = {
                'best_fitness': max(s['max_fitness'] for s in stats),
                'final_max_fitness': stats[-1]['max_fitness'],
                'final_mean_fitness': stats[-1]['mean_fitness'],
                'max_height_achieved': max(s['max_height'] for s in stats)
            }
        
        with open(os.path.join(self.output_dir, "advanced_summary.json"), 'w') as f:
            json.dump(summary, f, indent=2)
        
        print("\n" + "#"*70)
        print("# ADVANCED EXPERIMENTS COMPLETE")
        print("#"*70)
        print("\nResults Summary:")
        for exp_name, data in summary.items():
            print(f"  {exp_name}: Best Fitness = {data['best_fitness']:.3f}")
        
        return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run Advanced Encoding Experiments')
    parser.add_argument('--motor', action='store_true', help='Run motor-only experiment')
    parser.add_argument('--leg', action='store_true', help='Run leg-only experiment')
    parser.add_argument('--adaptive', action='store_true', help='Run adaptive mutation experiment')
    parser.add_argument('--all', action='store_true', help='Run all experiments')
    parser.add_argument('--output', type=str, default='advanced_results',
                       help='Output directory')
    
    args = parser.parse_args()
    
    experiment = AdvancedGAExperiment(output_dir=args.output)
    
    if args.motor:
        experiment.run_motor_only_experiment()
    elif args.leg:
        experiment.run_leg_only_experiment()
    elif args.adaptive:
        experiment.run_adaptive_mutation_experiment()
    elif args.all:
        experiment.run_all_advanced_experiments()
    else:
        print("Usage: python advanced_experiments.py [--motor|--leg|--adaptive|--all]")
        print("\nRunning quick test with motor-only experiment...")
        experiment.run_motor_only_experiment(pop_size=5, generations=5)

