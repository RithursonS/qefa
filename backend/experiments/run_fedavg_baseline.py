"""
Main Experiment Script: FedAvg Baseline

This script runs the baseline FedAvg experiment to establish 
the performance benchmark that QEFA will improve upon.

Expected behavior:
- Client with more data (5000 samples) gets 83% weight
- Client with less data (1000 samples) gets 17% weight
- If large client has noisy data, global model performance suffers
"""

import os
import sys
import yaml
import torch
import argparse
import random
import numpy as np
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models import get_model, count_parameters
from data import create_client_datasets, get_data_loaders
from client import create_clients
from server import FederatedServer


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Make CUDA operations deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_fedavg_experiment(config_path: str):
    """
    Run FedAvg baseline experiment
    
    Args:
        config_path: Path to configuration file
    """
    # Load configuration
    print("📋 Loading configuration...")
    config = load_config(config_path)
    print(f"  Config: {config_path}")
    
    # Set random seed for reproducibility
    seed = config.get('seed', 42)
    set_seed(seed)
    print(f"  Random Seed: {seed} (for reproducibility)")
    
    # Add timestamp to log directory to prevent overwriting
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    original_log_dir = config['logging']['log_dir']
    config['logging']['log_dir'] = f"{original_log_dir}_{timestamp}"
    print(f"  Log Directory: {config['logging']['log_dir']}")
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    
    # Create datasets
    print("\n📊 Creating datasets...")
    client_datasets, test_dataset, metadata = create_client_datasets(config)
    
    print(f"\n  Dataset Metadata:")
    for key, value in metadata.items():
        print(f"    {key}: {value}")
    
    # Create test loader
    test_loader = get_data_loaders(
        test_dataset,
        config['training']['batch_size'],
        shuffle=False
    )
    
    # Create model
    print("\n🧠 Creating model...")
    model = get_model(config)
    print(f"  Architecture: {config['model']['architecture']}")
    print(f"  Parameters: {count_parameters(model):,}")
    
    # Create clients
    print("\n👥 Creating clients...")
    clients = create_clients(model, client_datasets, config, device)
    print(f"  Number of clients: {len(clients)}")
    for i, client in enumerate(clients):
        print(f"    Client {i}: {client.training_metrics['num_samples']} samples")
    
    # Create server
    print("\n🖥️  Creating server...")
    server = FederatedServer(model, config, device)
    print(f"  Strategy: FedAvg (size-based weighting)")
    print(f"  Rounds: {config['federated']['num_rounds']}")
    
    # Initial evaluation
    print("\n" + "="*60)
    print("INITIAL EVALUATION (Before Training)")
    print("="*60)
    
    initial_metrics = server.evaluate(test_loader)
    print(f"Global Model:")
    print(f"  ├─ Test Loss: {initial_metrics['test_loss']:.4f}")
    print(f"  └─ Test Accuracy: {initial_metrics['test_accuracy']:.2f}%")
    
    # Training loop
    print("\n" + "="*60)
    print("FEDERATED TRAINING")
    print("="*60)
    
    for round_num in range(config['federated']['num_rounds']):
        # Train for one round
        round_metrics = server.train_round(clients, round_num)
        
        # Evaluate global model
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
        
        # Print evaluation results
        print(f"\n📈 Round {round_num + 1} Results:")
        print(f"  ├─ Avg Train Loss: {round_metrics['avg_train_loss']:.4f}")
        print(f"  ├─ Avg Train Accuracy: {round_metrics['avg_train_accuracy']:.2f}%")
        print(f"  ├─ Global Test Loss: {eval_metrics['test_loss']:.4f}")
        print(f"  └─ Global Test Accuracy: {eval_metrics['test_accuracy']:.2f}%")
        
        # Save model periodically
        if config['logging']['save_model'] and (round_num + 1) % config['logging']['save_frequency'] == 0:
            save_dir = Path(config['logging']['log_dir']) / "checkpoints"
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"global_model_round_{round_num + 1}.pt"
            server.save_model(str(save_path))
    
    # Final evaluation
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    
    final_metrics = server.evaluate(test_loader)
    print(f"\nGlobal Model Performance:")
    print(f"  ├─ Test Loss: {final_metrics['test_loss']:.4f}")
    print(f"  └─ Test Accuracy: {final_metrics['test_accuracy']:.2f}%")
    
    print(f"\nImprovement:")
    print(f"  └─ Accuracy: {initial_metrics['test_accuracy']:.2f}% → {final_metrics['test_accuracy']:.2f}%")
    print(f"      ({final_metrics['test_accuracy'] - initial_metrics['test_accuracy']:+.2f}%)")
    
    # Print client contribution summary
    print(f"\n📊 Client Contribution Summary (Avg Weight):")
    avg_weights = [
        sum(weights[i] for weights in server.global_metrics['client_weights']) / len(server.global_metrics['client_weights'])
        for i in range(len(clients))
    ]
    for i, (weight, samples, noise_rate) in enumerate(zip(avg_weights, metadata['client_data_sizes'], metadata['noise_rates'])):
        print(f"  Client {i}:")
        print(f"    ├─ Avg Weight: {weight:.3f} ({weight*100:.1f}%)")
        print(f"    ├─ Samples: {samples}")
        print(f"    └─ Noise Rate: {noise_rate*100:.1f}%")
    
    # Save final results
    print("\n💾 Saving results...")
    results_dir = Path(config['logging']['log_dir']) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metrics
    import json
    metrics_path = results_dir / "fedavg_metrics.json"
    with open(metrics_path, 'w') as f:
        # Convert to JSON-serializable format
        json_metrics = {
            'config': config_path,
            'metadata': metadata,
            'initial_metrics': initial_metrics,
            'final_metrics': final_metrics,
            'round_metrics': {
                'round': server.global_metrics['round'],
                'train_loss': server.global_metrics['train_loss'],
                'train_accuracy': server.global_metrics['train_accuracy'],
                'test_loss': server.global_metrics['test_loss'],
                'test_accuracy': server.global_metrics['test_accuracy']
            }
        }
        json.dump(json_metrics, f, indent=2)
    
    print(f"  ├─ Metrics saved to {metrics_path}")
    
    # Save final model
    final_model_path = results_dir / "fedavg_final_model.pt"
    server.save_model(str(final_model_path))
    
    print("\n✅ Experiment completed successfully!")
    print(f"📁 Results saved to: {results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run FedAvg Baseline Experiment")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/mnist_non_iid.yaml",
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("QEFA PROJECT - Week 1: FedAvg Baseline")
    print("="*60)
    
    run_fedavg_experiment(args.config)
