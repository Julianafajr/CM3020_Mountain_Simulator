"""
Visualization Utilities for Mountain Climbing GA Results
=========================================================
This module provides functions to create graphs and tables from experiment results.

Author: [Student Name]
Course: CM3020 Artificial Intelligence
Assignment: Mid-term Coursework Part B

Features:
- Fitness over generations plots
- Comparison bar charts
- Height achievement histograms
- Summary tables
"""

import os
import json
import numpy as np

# Use non-interactive backend for saving figures without display
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_experiment_stats(json_file):
    """Load experiment statistics from a JSON file."""
    with open(json_file, 'r') as f:
        data = json.load(f)
    return data


def plot_fitness_over_generations(stats_list, labels, output_file, title="Fitness Over Generations"):
    """
    Plot fitness curves for one or more experiments.
    
    Args:
        stats_list: List of statistics arrays (each from a different experiment)
        labels: List of labels for each experiment
        output_file: Path to save the figure
        title: Plot title
    """
    plt.figure(figsize=(12, 6))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(stats_list)))
    
    for i, (stats, label) in enumerate(zip(stats_list, labels)):
        generations = [s['generation'] for s in stats]
        max_fitness = [s['max_fitness'] for s in stats]
        mean_fitness = [s['mean_fitness'] for s in stats]
        
        plt.plot(generations, max_fitness, '-', color=colors[i], 
                linewidth=2, label=f'{label} (Max)')
        plt.plot(generations, mean_fitness, '--', color=colors[i], 
                linewidth=1, alpha=0.7, label=f'{label} (Mean)')
    
    plt.xlabel('Generation', fontsize=12)
    plt.ylabel('Fitness', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")


def plot_height_over_generations(stats_list, labels, output_file, title="Maximum Height Over Generations"):
    """
    Plot maximum height achieved over generations.
    
    Args:
        stats_list: List of statistics arrays
        labels: List of labels for each experiment
        output_file: Path to save the figure
        title: Plot title
    """
    plt.figure(figsize=(12, 6))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(stats_list)))
    
    for i, (stats, label) in enumerate(zip(stats_list, labels)):
        generations = [s['generation'] for s in stats]
        max_height = [s['max_height'] for s in stats]
        mean_height = [s['mean_height'] for s in stats]
        
        plt.plot(generations, max_height, '-', color=colors[i], 
                linewidth=2, label=f'{label} (Max)')
        plt.plot(generations, mean_height, '--', color=colors[i], 
                linewidth=1, alpha=0.7, label=f'{label} (Mean)')
    
    plt.xlabel('Generation', fontsize=12)
    plt.ylabel('Height', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")


def plot_comparison_bar_chart(data_dict, metric, output_file, title="Comparison"):
    """
    Create a bar chart comparing different experimental conditions.
    
    Args:
        data_dict: Dictionary with condition names as keys and stats as values
        metric: Which metric to compare ('best_fitness_ever', 'final_max_fitness', etc.)
        output_file: Path to save the figure
        title: Plot title
    """
    plt.figure(figsize=(10, 6))
    
    names = list(data_dict.keys())
    values = [data_dict[name][metric] for name in names]
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(names)))
    
    bars = plt.bar(names, values, color=colors, edgecolor='black', linewidth=1.2)
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.xlabel('Experimental Condition', fontsize=12)
    plt.ylabel(metric.replace('_', ' ').title(), fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")


def plot_links_over_generations(stats_list, labels, output_file, title="Creature Complexity Over Generations"):
    """
    Plot average number of links (creature complexity) over generations.
    
    Args:
        stats_list: List of statistics arrays
        labels: List of labels for each experiment
        output_file: Path to save the figure
        title: Plot title
    """
    plt.figure(figsize=(12, 6))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(stats_list)))
    
    for i, (stats, label) in enumerate(zip(stats_list, labels)):
        generations = [s['generation'] for s in stats]
        mean_links = [s['mean_links'] for s in stats]
        max_links = [s['max_links'] for s in stats]
        
        plt.plot(generations, mean_links, '-', color=colors[i], 
                linewidth=2, label=f'{label} (Mean)')
        plt.plot(generations, max_links, '--', color=colors[i], 
                linewidth=1, alpha=0.7, label=f'{label} (Max)')
    
    plt.xlabel('Generation', fontsize=12)
    plt.ylabel('Number of Links', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='upper right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")


def create_summary_table(results_dict, output_file):
    """
    Create a summary table in markdown format.
    
    Args:
        results_dict: Dictionary with experiment results
        output_file: Path to save the markdown file
    """
    with open(output_file, 'w') as f:
        f.write("# Experiment Results Summary\n\n")
        
        for exp_name, conditions in results_dict.items():
            f.write(f"## {exp_name.replace('_', ' ').title()}\n\n")
            f.write("| Condition | Best Fitness | Final Max | Final Mean |\n")
            f.write("|-----------|--------------|-----------|------------|\n")
            
            for condition, data in conditions.items():
                best = data.get('best_fitness_ever', data.get('final_max_fitness', 0))
                final_max = data.get('final_max_fitness', 0)
                final_mean = data.get('final_mean_fitness', 0)
                f.write(f"| {condition} | {best:.3f} | {final_max:.3f} | {final_mean:.3f} |\n")
            
            f.write("\n")
    
    print(f"Saved: {output_file}")


def create_latex_table(results_dict, output_file):
    """
    Create a summary table in LaTeX format for the report.
    
    Args:
        results_dict: Dictionary with experiment results
        output_file: Path to save the LaTeX file
    """
    with open(output_file, 'w') as f:
        f.write("% LaTeX Table - Experiment Results\n\n")
        
        for exp_name, conditions in results_dict.items():
            f.write(f"% {exp_name.replace('_', ' ').title()}\n")
            f.write("\\begin{table}[h]\n")
            f.write("\\centering\n")
            f.write("\\caption{" + exp_name.replace('_', ' ').title() + " Experiment Results}\n")
            f.write("\\begin{tabular}{|l|c|c|c|}\n")
            f.write("\\hline\n")
            f.write("Condition & Best Fitness & Final Max & Final Mean \\\\\n")
            f.write("\\hline\n")
            
            for condition, data in conditions.items():
                best = data.get('best_fitness_ever', data.get('final_max_fitness', 0))
                final_max = data.get('final_max_fitness', 0)
                final_mean = data.get('final_mean_fitness', 0)
                f.write(f"{condition} & {best:.3f} & {final_max:.3f} & {final_mean:.3f} \\\\\n")
            
            f.write("\\hline\n")
            f.write("\\end{tabular}\n")
            f.write("\\end{table}\n\n")
    
    print(f"Saved: {output_file}")


def visualize_single_experiment(stats_file, output_dir):
    """
    Create all visualizations for a single experiment.
    
    Args:
        stats_file: Path to the stats JSON file
        output_dir: Directory to save figures
    """
    os.makedirs(output_dir, exist_ok=True)
    
    data = load_experiment_stats(stats_file)
    stats = data['statistics']
    params = data.get('parameters', {})
    
    # Plot fitness
    plot_fitness_over_generations(
        [stats], 
        [f"Pop={params.get('pop_size', '?')}, Genes={params.get('gene_count', '?')}"],
        os.path.join(output_dir, "fitness_curve.png"),
        "Fitness Over Generations"
    )
    
    # Plot height
    plot_height_over_generations(
        [stats],
        ["Experiment"],
        os.path.join(output_dir, "height_curve.png"),
        "Maximum Height Over Generations"
    )
    
    # Plot complexity
    plot_links_over_generations(
        [stats],
        ["Experiment"],
        os.path.join(output_dir, "complexity_curve.png"),
        "Creature Complexity Over Generations"
    )
    
    print(f"Visualizations saved to {output_dir}/")


def visualize_experiment_comparison(experiment_dirs, output_dir):
    """
    Create comparison visualizations for multiple experiments.
    
    Args:
        experiment_dirs: Dictionary mapping labels to experiment directories
        output_dir: Directory to save figures
    """
    os.makedirs(output_dir, exist_ok=True)
    
    all_stats = {}
    
    # Load all experiment data
    for label, exp_dir in experiment_dirs.items():
        # Find the stats file
        stats_file = None
        for f in os.listdir(exp_dir):
            if f.startswith('stats_') and f.endswith('.json'):
                stats_file = os.path.join(exp_dir, f)
                break
        
        if stats_file:
            data = load_experiment_stats(stats_file)
            all_stats[label] = data['statistics']
    
    if not all_stats:
        print("No experiment data found!")
        return
    
    # Create comparison plots
    stats_list = list(all_stats.values())
    labels = list(all_stats.keys())
    
    plot_fitness_over_generations(
        stats_list, labels,
        os.path.join(output_dir, "fitness_comparison.png"),
        "Fitness Comparison Across Experiments"
    )
    
    plot_height_over_generations(
        stats_list, labels,
        os.path.join(output_dir, "height_comparison.png"),
        "Height Achievement Comparison"
    )
    
    plot_links_over_generations(
        stats_list, labels,
        os.path.join(output_dir, "complexity_comparison.png"),
        "Creature Complexity Comparison"
    )
    
    # Create bar chart of final results
    final_results = {}
    for label, stats in all_stats.items():
        final_results[label] = {
            'best_fitness_ever': max(s['max_fitness'] for s in stats),
            'final_max_fitness': stats[-1]['max_fitness'],
            'final_mean_fitness': stats[-1]['mean_fitness']
        }
    
    plot_comparison_bar_chart(
        final_results, 'best_fitness_ever',
        os.path.join(output_dir, "best_fitness_comparison.png"),
        "Best Fitness Comparison"
    )
    
    # Create summary tables
    create_summary_table({'comparison': final_results}, 
                        os.path.join(output_dir, "summary_table.md"))
    create_latex_table({'comparison': final_results}, 
                      os.path.join(output_dir, "summary_table.tex"))
    
    print(f"Comparison visualizations saved to {output_dir}/")


def generate_sample_visualizations():
    """
    Generate sample visualizations with dummy data for testing.
    """
    output_dir = "sample_visualizations"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create dummy stats
    dummy_stats_1 = []
    dummy_stats_2 = []
    dummy_stats_3 = []
    
    for gen in range(50):
        # Simulate improving fitness over generations
        base_fitness = 5 + gen * 0.3 + np.random.randn() * 2
        
        dummy_stats_1.append({
            'generation': gen,
            'max_fitness': base_fitness + 3,
            'mean_fitness': base_fitness,
            'min_fitness': base_fitness - 2,
            'std_fitness': 2.0,
            'max_height': (base_fitness + 3) / 10,
            'mean_height': base_fitness / 10,
            'mean_links': 5 + gen * 0.05,
            'max_links': 8 + gen // 10
        })
        
        dummy_stats_2.append({
            'generation': gen,
            'max_fitness': base_fitness + 2 + np.random.randn(),
            'mean_fitness': base_fitness - 1,
            'min_fitness': base_fitness - 3,
            'std_fitness': 2.5,
            'max_height': (base_fitness + 2) / 10,
            'mean_height': (base_fitness - 1) / 10,
            'mean_links': 4 + gen * 0.03,
            'max_links': 7 + gen // 12
        })
        
        dummy_stats_3.append({
            'generation': gen,
            'max_fitness': base_fitness + 4 + np.random.randn() * 0.5,
            'mean_fitness': base_fitness + 0.5,
            'min_fitness': base_fitness - 1,
            'std_fitness': 1.5,
            'max_height': (base_fitness + 4) / 10,
            'mean_height': (base_fitness + 0.5) / 10,
            'mean_links': 6 + gen * 0.08,
            'max_links': 10 + gen // 8
        })
    
    # Generate plots
    plot_fitness_over_generations(
        [dummy_stats_1, dummy_stats_2, dummy_stats_3],
        ["Pop=10", "Pop=20", "Pop=50"],
        os.path.join(output_dir, "sample_fitness_comparison.png"),
        "Sample Fitness Comparison (Population Size)"
    )
    
    plot_height_over_generations(
        [dummy_stats_1, dummy_stats_2, dummy_stats_3],
        ["Pop=10", "Pop=20", "Pop=50"],
        os.path.join(output_dir, "sample_height_comparison.png"),
        "Sample Height Comparison"
    )
    
    plot_links_over_generations(
        [dummy_stats_1, dummy_stats_2, dummy_stats_3],
        ["Pop=10", "Pop=20", "Pop=50"],
        os.path.join(output_dir, "sample_complexity_comparison.png"),
        "Sample Complexity Comparison"
    )
    
    # Bar chart
    sample_results = {
        "Pop=10": {"best_fitness_ever": 22.5, "final_max_fitness": 20.1, "final_mean_fitness": 15.3},
        "Pop=20": {"best_fitness_ever": 25.8, "final_max_fitness": 24.2, "final_mean_fitness": 18.7},
        "Pop=50": {"best_fitness_ever": 30.2, "final_max_fitness": 28.9, "final_mean_fitness": 22.1}
    }
    
    plot_comparison_bar_chart(
        sample_results, 'best_fitness_ever',
        os.path.join(output_dir, "sample_bar_chart.png"),
        "Sample Best Fitness Comparison"
    )
    
    # Tables
    create_summary_table({'population_size': sample_results}, 
                        os.path.join(output_dir, "sample_summary.md"))
    create_latex_table({'population_size': sample_results}, 
                      os.path.join(output_dir, "sample_summary.tex"))
    
    print(f"\nSample visualizations created in {output_dir}/")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize GA Experiment Results')
    parser.add_argument('--sample', action='store_true',
                        help='Generate sample visualizations with dummy data')
    parser.add_argument('--stats', type=str,
                        help='Path to stats JSON file for single experiment')
    parser.add_argument('--output', type=str, default='visualizations',
                        help='Output directory for figures')
    
    args = parser.parse_args()
    
    if args.sample:
        generate_sample_visualizations()
    elif args.stats:
        visualize_single_experiment(args.stats, args.output)
    else:
        print("Usage:")
        print("  python visualize_results.py --sample  # Generate sample graphs")
        print("  python visualize_results.py --stats path/to/stats.json  # Visualize experiment")
        print("\nGenerating sample visualizations...")
        generate_sample_visualizations()

