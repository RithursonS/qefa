"""
Run QEFA Experiments with Multiple Seeds

This script runs both FedAvg and QEFA experiments across multiple seeds
to evaluate consistency and statistical significance of results.
"""

import os
import sys
import json
import yaml
import torch
import random
import numpy as np
import argparse
from pathlib import Path
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models import get_model
from data import create_client_datasets, get_data_loaders
from client import create_clients
from server import FederatedServer


def set_seed(seed: int):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def run_single_experiment(config_path: str, seed: int, silent: bool = True):
    """Run a single experiment with a specific seed"""
    config = load_config(config_path)
    set_seed(seed)
    config['seed'] = seed
    
    # Disable detailed logging
    config['logging']['log_dir'] = f"./logs/multi_seed_run/{seed}"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create datasets
    client_datasets, test_dataset, metadata = create_client_datasets(config)
    test_loader = get_data_loaders(test_dataset, config['training']['batch_size'], shuffle=False)
    
    # Create model and clients
    model = get_model(config)
    clients = create_clients(model, client_datasets, config, device)
    server = FederatedServer(model, config, device)
    
    # Training loop
    for round_num in range(config['federated']['num_rounds']):
        round_metrics = server.train_round(clients, round_num)
        eval_metrics = server.evaluate(test_loader)
        
        # Log metrics
        server.global_metrics['round'].append(round_num)
        server.global_metrics['train_loss'].append(round_metrics['avg_train_loss'])
        server.global_metrics['train_accuracy'].append(round_metrics['avg_train_accuracy'])
        server.global_metrics['test_loss'].append(eval_metrics['test_loss'])
        server.global_metrics['test_accuracy'].append(eval_metrics['test_accuracy'])
        server.global_metrics['client_weights'].append(
            round_metrics['aggregation_info']['client_weights']
        )
        
        if not silent and (round_num + 1) % 5 == 0:
            print(f"    Round {round_num + 1}/20: {eval_metrics['test_accuracy']:.2f}%")
    
    # Final evaluation
    final_metrics = server.evaluate(test_loader)
    
    # Calculate average client weights
    avg_weights = [
        sum([w[i] for w in server.global_metrics['client_weights']]) / len(server.global_metrics['client_weights'])
        for i in range(len(clients))
    ]
    
    return {
        'test_accuracy': final_metrics['test_accuracy'],
        'test_loss': final_metrics['test_loss'],
        'avg_client_weights': avg_weights,
        'round_accuracies': server.global_metrics['test_accuracy'],
        'round_losses': server.global_metrics['test_loss']
    }


def run_multi_seed_experiments(seeds: list, fedavg_config: str, qefa_config: str):
    """Run experiments across multiple seeds"""
    print("="*70)
    print("MULTI-SEED QEFA EVALUATION")
    print("="*70)
    print(f"Seeds: {seeds}")
    print(f"Total experiments: {len(seeds) * 2} (FedAvg + QEFA per seed)")
    print("="*70)
    
    results = []
    
    for i, seed in enumerate(seeds, 1):
        print(f"\n[{i}/{len(seeds)}] Running Seed {seed}...")
        
        # Run FedAvg
        print(f"  ├─ FedAvg...", end=" ", flush=True)
        fedavg_result = run_single_experiment(fedavg_config, seed, silent=True)
        fedavg_acc = fedavg_result['test_accuracy']
        print(f"✓ {fedavg_acc:.2f}%")
        
        # Run QEFA
        print(f"  ├─ QEFA...", end="   ", flush=True)
        qefa_result = run_single_experiment(qefa_config, seed, silent=True)
        qefa_acc = qefa_result['test_accuracy']
        print(f"✓ {qefa_acc:.2f}%")
        
        # Calculate improvement
        improvement = qefa_acc - fedavg_acc
        print(f"  └─ Improvement: {improvement:+.2f}pp")
        
        results.append({
            'seed': seed,
            'fedavg_accuracy': fedavg_acc,
            'fedavg_loss': fedavg_result['test_loss'],
            'qefa_accuracy': qefa_acc,
            'qefa_loss': qefa_result['test_loss'],
            'improvement': improvement,
            'qefa_client_0_weight': qefa_result['avg_client_weights'][0] * 100,
            'fedavg_client_0_weight': fedavg_result['avg_client_weights'][0] * 100,
            'fedavg_round_accuracies': fedavg_result['round_accuracies'],
            'qefa_round_accuracies': qefa_result['round_accuracies']
        })
    
    return results


def save_results(results: list, output_dir: str = "logs/multi_seed_results"):
    """Save results to JSON and CSV"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save detailed JSON
    with open(f"{output_dir}/detailed_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save summary CSV
    df = pd.DataFrame([{
        'seed': r['seed'],
        'fedavg_accuracy': r['fedavg_accuracy'],
        'qefa_accuracy': r['qefa_accuracy'],
        'improvement': r['improvement'],
        'qefa_client_0_weight': r['qefa_client_0_weight']
    } for r in results])
    df.to_csv(f"{output_dir}/summary.csv", index=False)
    
    print(f"\n💾 Results saved to: {output_dir}/")
    return df


def print_statistics(results: list):
    """Print statistical summary"""
    improvements = [r['improvement'] for r in results]
    fedavg_accs = [r['fedavg_accuracy'] for r in results]
    qefa_accs = [r['qefa_accuracy'] for r in results]
    
    print("\n" + "="*70)
    print("STATISTICAL SUMMARY")
    print("="*70)
    
    print("\nFedAvg Accuracy:")
    print(f"  Mean:   {np.mean(fedavg_accs):.2f}% ± {np.std(fedavg_accs):.2f}%")
    print(f"  Range:  [{np.min(fedavg_accs):.2f}%, {np.max(fedavg_accs):.2f}%]")
    
    print("\nQEFA Accuracy:")
    print(f"  Mean:   {np.mean(qefa_accs):.2f}% ± {np.std(qefa_accs):.2f}%")
    print(f"  Range:  [{np.min(qefa_accs):.2f}%, {np.max(qefa_accs):.2f}%]")
    
    print("\nImprovement:")
    print(f"  Mean:   {np.mean(improvements):+.2f}pp ± {np.std(improvements):.2f}pp")
    print(f"  Range:  [{np.min(improvements):+.2f}pp, {np.max(improvements):+.2f}pp]")
    print(f"  Median: {np.median(improvements):+.2f}pp")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Run QEFA experiments with multiple seeds')
    parser.add_argument('--num-seeds', type=int, default=10,
                        help='Number of seeds to run (default: 10)')
    parser.add_argument('--start-seed', type=int, default=1,
                        help='Starting seed value (default: 1)')
    args = parser.parse_args()
    
    # Seeds to test
    seeds = list(range(args.start_seed, args.start_seed + args.num_seeds))
    
    print(f"\n🔢 Running experiments with {args.num_seeds} seeds ({seeds[0]}-{seeds[-1]})")
    print(f"   Estimated time: ~{args.num_seeds * 16} minutes\n")
    
    # Config paths
    fedavg_config = "configs/mnist_non_iid.yaml"
    qefa_config = "configs/mnist_non_iid_qefa.yaml"
    
    # Run experiments
    start_time = datetime.now()
    results = run_multi_seed_experiments(seeds, fedavg_config, qefa_config)
    end_time = datetime.now()
    
    # Print results table
    print("\n" + "="*70)
    print("DETAILED RESULTS")
    print("="*70)
    print(f"{'Seed':<6} {'FedAvg':<10} {'QEFA':<10} {'Improve':<12} {'Clean Wt':<10}")
    print("-"*70)
    for r in results:
        print(f"{r['seed']:<6} {r['fedavg_accuracy']:>6.2f}%   "
              f"{r['qefa_accuracy']:>6.2f}%   {r['improvement']:>+6.2f}pp      "
              f"{r['qefa_client_0_weight']:>5.1f}%")
    
    # Print statistics
    print_statistics(results)
    
    # Save results
    df = save_results(results)
    
    print(f"\n⏱️  Total time: {(end_time - start_time).total_seconds() / 60:.1f} minutes")
    print(f"✅ Multi-seed evaluation complete!")
