"""
Multi-Seed IID Experiments for QEFA

Runs both FedAvg and QEFA on IID data with multiple random seeds
to evaluate statistical performance.
"""

import os
import sys
import json
import yaml
import time
import random
import numpy as np
import torch
import argparse
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models import get_model, count_parameters
from data import create_client_datasets, get_data_loaders
from client import create_clients
from server import FederatedServer


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_single_experiment(config_path, seed, silent=False):
    """Run a single experiment with given seed."""
    
    # Set seed
    set_seed(seed)
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override seed in config
    config['seed'] = seed
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create datasets
    client_datasets, test_dataset, metadata = create_client_datasets(config)
    
    # Create test loader
    test_loader = get_data_loaders(
        test_dataset,
        config['training']['batch_size'],
        shuffle=False
    )
    
    # Create model
    model = get_model(config)
    
    # Create clients
    clients = create_clients(model, client_datasets, config, device)
    
    # Create server
    server = FederatedServer(model, config, device)
    
    # Train
    if not silent:
        print(f"  Starting training...", flush=True)
    
    round_accuracies = []
    client_weights = None
    
    for round_num in range(config['federated']['num_rounds']):
        # Train for one round
        round_metrics = server.train_round(clients, round_num)
        
        # Evaluate global model
        eval_metrics = server.evaluate(test_loader)
        accuracy = eval_metrics['test_accuracy']
        
        round_accuracies.append(accuracy)
        
        # Store client weights from last round
        if round_num == config['federated']['num_rounds'] - 1:
            client_weights = round_metrics['aggregation_info']['client_weights']
        
        if not silent and (round_num + 1) % 5 == 0:
            print(f"    Round {round_num + 1}/20: {accuracy:.2f}%", flush=True)
    
    final_accuracy = round_accuracies[-1]
    
    # Default weights if not available
    if client_weights is None:
        client_weights = [0.5, 0.5]
    
    return {
        'final_accuracy': final_accuracy,
        'round_accuracies': round_accuracies,
        'client_weights': client_weights
    }


def run_multi_seed_experiments(seeds, fedavg_config, qefa_config):
    """Run experiments for multiple seeds."""
    
    results = []
    
    print("\n" + "="*70)
    print("MULTI-SEED IID QEFA EVALUATION")
    print("="*70)
    print(f"Seeds: {seeds}")
    print(f"Total experiments: {len(seeds) * 2} (FedAvg + QEFA per seed)")
    print("="*70 + "\n")
    
    start_time = time.time()
    
    for i, seed in enumerate(seeds, 1):
        print(f"[{i}/{len(seeds)}] Running Seed {seed}...")
        
        # Run FedAvg
        print(f"  ├─ FedAvg...", end=' ', flush=True)
        fedavg_result = run_single_experiment(fedavg_config, seed, silent=True)
        fedavg_acc = fedavg_result['final_accuracy']
        print(f"✓ {fedavg_acc:.2f}%")
        
        # Run QEFA
        print(f"  ├─ QEFA...", end='   ', flush=True)
        qefa_result = run_single_experiment(qefa_config, seed, silent=True)
        qefa_acc = qefa_result['final_accuracy']
        print(f"✓ {qefa_acc:.2f}%")
        
        improvement = qefa_acc - fedavg_acc
        print(f"  └─ Improvement: {improvement:+.2f}pp\n")
        
        # Store results
        result = {
            'seed': seed,
            'fedavg_accuracy': fedavg_acc,
            'qefa_accuracy': qefa_acc,
            'improvement': improvement,
            'fedavg_round_accuracies': fedavg_result['round_accuracies'],
            'qefa_round_accuracies': qefa_result['round_accuracies'],
            'fedavg_client_0_weight': fedavg_result['client_weights'][0] * 100,
            'qefa_client_0_weight': qefa_result['client_weights'][0] * 100
        }
        results.append(result)
    
    elapsed_time = time.time() - start_time
    
    # Print summary statistics
    print_statistics(results, elapsed_time)
    
    return results


def save_results(results, output_dir):
    """Save results to JSON and CSV files."""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save detailed JSON
    json_path = output_dir / 'detailed_results.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save summary CSV
    csv_path = output_dir / 'summary.csv'
    with open(csv_path, 'w') as f:
        f.write('seed,fedavg_accuracy,qefa_accuracy,improvement,qefa_client_0_weight\n')
        for r in results:
            f.write(f"{r['seed']},{r['fedavg_accuracy']:.2f},{r['qefa_accuracy']:.2f},"
                   f"{r['improvement']:.2f},{r['qefa_client_0_weight']:.2f}\n")
    
    print(f"\n💾 Results saved to: {output_dir}/")


def print_statistics(results, elapsed_time):
    """Print statistical summary."""
    
    fedavg_accs = [r['fedavg_accuracy'] for r in results]
    qefa_accs = [r['qefa_accuracy'] for r in results]
    improvements = [r['improvement'] for r in results]
    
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
    
    print(f"\n⏱️  Total time: {elapsed_time/60:.1f} minutes")
    print("="*70)
    print("✅ Multi-seed IID evaluation complete!\n")


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Run IID experiments with multiple seeds')
    parser.add_argument('--num-seeds', type=int, default=10,
                        help='Number of seeds to run (default: 10)')
    parser.add_argument('--start-seed', type=int, default=1,
                        help='Starting seed value (default: 1)')
    args = parser.parse_args()
    
    # Configuration
    seeds = list(range(args.start_seed, args.start_seed + args.num_seeds))
    
    print(f"\n🔢 Running IID experiments with {args.num_seeds} seeds ({seeds[0]}-{seeds[-1]})")
    print(f"   Estimated time: ~{args.num_seeds * 8} minutes\n")
    
    fedavg_config = 'configs/mnist_iid.yaml'
    qefa_config = 'configs/mnist_iid_qefa.yaml'
    output_dir = 'logs/multi_seed_results_iid'
    
    # Run experiments
    results = run_multi_seed_experiments(seeds, fedavg_config, qefa_config)
    
    # Save results
    save_results(results, output_dir)
    
    print(f"📊 To generate plots, run: python visualize_multi_seed_results_iid.py")
