"""
Experiment Runner for Mountain Climbing GA
===========================================
This script runs multiple experiments with different GA settings to compare
their effectiveness for evolving mountain-climbing creatures.

Author: [Student Name]
Course: CM3020 Artificial Intelligence
Assignment: Mid-term Coursework Part B

The experiments test:
1. Different population sizes
2. Different mutation rates
3. Different gene counts
4. Different simulation durations
"""

import os
import json
import time
from datetime import datetime
from mountain_ga import MountainGAExperiment


def run_population_size_experiments(base_output_dir="experiments"):
    """
    Experiment 1: Effect of population size on evolution.
    
    Tests population sizes: 10, 20, 30, 50
    """
    print("\n" + "="*70)
    print("EXPERIMENT 1: Population Size Comparison")
    print("="*70)
    
    population_sizes = [10, 20, 30, 50]
    results = {}
    
    for pop_size in population_sizes:
        print(f"\n--- Testing population size: {pop_size} ---")
        output_dir = os.path.join(base_output_dir, f"pop_size_{pop_size}")
        
        experiment = MountainGAExperiment(
            pop_size=pop_size,
            gene_count=4,
            mutation_rate=0.1,
            shrink_rate=0.25,
            grow_rate=0.1,
            iterations=2400,
            output_dir=output_dir
        )
        
        stats = experiment.run(num_generations=30)
        results[f"pop_{pop_size}"] = {
            'final_max_fitness': stats[-1]['max_fitness'],
            'final_mean_fitness': stats[-1]['mean_fitness'],
            'best_fitness_ever': experiment.best_fitness_ever,
            'stats': stats
        }
    
    return results


def run_mutation_rate_experiments(base_output_dir="experiments"):
    """
    Experiment 2: Effect of mutation rate on evolution.
    
    Tests mutation rates: 0.05, 0.1, 0.2, 0.3
    """
    print("\n" + "="*70)
    print("EXPERIMENT 2: Mutation Rate Comparison")
    print("="*70)
    
    mutation_rates = [0.05, 0.1, 0.2, 0.3]
    results = {}
    
    for mut_rate in mutation_rates:
        print(f"\n--- Testing mutation rate: {mut_rate} ---")
        output_dir = os.path.join(base_output_dir, f"mut_rate_{mut_rate}")
        
        experiment = MountainGAExperiment(
            pop_size=20,
            gene_count=4,
            mutation_rate=mut_rate,
            shrink_rate=0.25,
            grow_rate=0.1,
            iterations=2400,
            output_dir=output_dir
        )
        
        stats = experiment.run(num_generations=30)
        results[f"mut_{mut_rate}"] = {
            'final_max_fitness': stats[-1]['max_fitness'],
            'final_mean_fitness': stats[-1]['mean_fitness'],
            'best_fitness_ever': experiment.best_fitness_ever,
            'stats': stats
        }
    
    return results


def run_gene_count_experiments(base_output_dir="experiments"):
    """
    Experiment 3: Effect of gene count (creature complexity) on evolution.
    
    Tests gene counts: 2, 3, 4, 5, 6
    """
    print("\n" + "="*70)
    print("EXPERIMENT 3: Gene Count (Complexity) Comparison")
    print("="*70)
    
    gene_counts = [2, 3, 4, 5, 6]
    results = {}
    
    for gene_count in gene_counts:
        print(f"\n--- Testing gene count: {gene_count} ---")
        output_dir = os.path.join(base_output_dir, f"gene_count_{gene_count}")
        
        experiment = MountainGAExperiment(
            pop_size=20,
            gene_count=gene_count,
            mutation_rate=0.1,
            shrink_rate=0.25,
            grow_rate=0.1,
            iterations=2400,
            output_dir=output_dir
        )
        
        stats = experiment.run(num_generations=30)
        results[f"genes_{gene_count}"] = {
            'final_max_fitness': stats[-1]['max_fitness'],
            'final_mean_fitness': stats[-1]['mean_fitness'],
            'best_fitness_ever': experiment.best_fitness_ever,
            'stats': stats
        }
    
    return results


def run_simulation_length_experiments(base_output_dir="experiments"):
    """
    Experiment 4: Effect of simulation duration on fitness evaluation.
    
    Tests iterations: 1200, 2400, 3600, 4800
    """
    print("\n" + "="*70)
    print("EXPERIMENT 4: Simulation Duration Comparison")
    print("="*70)
    
    iteration_counts = [1200, 2400, 3600, 4800]
    results = {}
    
    for iterations in iteration_counts:
        print(f"\n--- Testing iterations: {iterations} ---")
        output_dir = os.path.join(base_output_dir, f"iterations_{iterations}")
        
        experiment = MountainGAExperiment(
            pop_size=20,
            gene_count=4,
            mutation_rate=0.1,
            shrink_rate=0.25,
            grow_rate=0.1,
            iterations=iterations,
            output_dir=output_dir
        )
        
        stats = experiment.run(num_generations=30)
        results[f"iter_{iterations}"] = {
            'final_max_fitness': stats[-1]['max_fitness'],
            'final_mean_fitness': stats[-1]['mean_fitness'],
            'best_fitness_ever': experiment.best_fitness_ever,
            'stats': stats
        }
    
    return results


def run_all_experiments():
    """
    Run all experiments and save combined results.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_output_dir = f"experiments_{timestamp}"
    os.makedirs(base_output_dir, exist_ok=True)
    
    print("\n" + "#"*70)
    print("# MOUNTAIN CLIMBING GA - COMPREHENSIVE EXPERIMENTS")
    print("#"*70)
    print(f"Output directory: {base_output_dir}")
    
    start_time = time.time()
    
    all_results = {}
    
    # Run each experiment set
    all_results['population_size'] = run_population_size_experiments(
        os.path.join(base_output_dir, "exp1_population")
    )
    
    all_results['mutation_rate'] = run_mutation_rate_experiments(
        os.path.join(base_output_dir, "exp2_mutation")
    )
    
    all_results['gene_count'] = run_gene_count_experiments(
        os.path.join(base_output_dir, "exp3_genes")
    )
    
    all_results['simulation_length'] = run_simulation_length_experiments(
        os.path.join(base_output_dir, "exp4_iterations")
    )
    
    elapsed_time = time.time() - start_time
    
    # Save combined results
    summary_file = os.path.join(base_output_dir, "all_experiments_summary.json")
    with open(summary_file, 'w') as f:
        # Create a summary without full stats (too large)
        summary = {}
        for exp_name, exp_results in all_results.items():
            summary[exp_name] = {}
            for setting, data in exp_results.items():
                summary[exp_name][setting] = {
                    'final_max_fitness': data['final_max_fitness'],
                    'final_mean_fitness': data['final_mean_fitness'],
                    'best_fitness_ever': data['best_fitness_ever']
                }
        json.dump(summary, f, indent=2)
    
    print("\n" + "#"*70)
    print("# ALL EXPERIMENTS COMPLETE")
    print("#"*70)
    print(f"Total time: {elapsed_time/60:.1f} minutes")
    print(f"Results saved to: {base_output_dir}/")
    
    # Print summary table
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    
    for exp_name, exp_results in all_results.items():
        print(f"\n{exp_name.upper()}:")
        print("-" * 50)
        for setting, data in exp_results.items():
            print(f"  {setting}: Best={data['best_fitness_ever']:.3f}, "
                  f"Final Max={data['final_max_fitness']:.3f}")
    
    return all_results


def run_quick_test():
    """
    Run a quick test with minimal settings to verify everything works.
    """
    print("\n" + "="*70)
    print("QUICK TEST - Verifying System")
    print("="*70)
    
    output_dir = "quick_test_results"
    
    experiment = MountainGAExperiment(
        pop_size=5,
        gene_count=3,
        mutation_rate=0.1,
        iterations=1200,  # Shorter simulation
        output_dir=output_dir
    )
    
    stats = experiment.run(num_generations=5)
    
    print("\nQuick test complete!")
    print(f"Best fitness: {experiment.best_fitness_ever:.3f}")
    
    return stats


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run GA Experiments')
    parser.add_argument('--quick', action='store_true',
                        help='Run quick test only')
    parser.add_argument('--exp1', action='store_true',
                        help='Run population size experiment only')
    parser.add_argument('--exp2', action='store_true',
                        help='Run mutation rate experiment only')
    parser.add_argument('--exp3', action='store_true',
                        help='Run gene count experiment only')
    parser.add_argument('--exp4', action='store_true',
                        help='Run simulation length experiment only')
    parser.add_argument('--all', action='store_true',
                        help='Run all experiments')
    
    args = parser.parse_args()
    
    if args.quick:
        run_quick_test()
    elif args.exp1:
        run_population_size_experiments()
    elif args.exp2:
        run_mutation_rate_experiments()
    elif args.exp3:
        run_gene_count_experiments()
    elif args.exp4:
        run_simulation_length_experiments()
    elif args.all:
        run_all_experiments()
    else:
        print("Usage: python run_experiments.py [--quick|--exp1|--exp2|--exp3|--exp4|--all]")
        print("\nRunning quick test by default...")
        run_quick_test()

