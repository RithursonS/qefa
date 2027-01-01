"""
Federated Learning Server Implementation

Handles:
- Model aggregation (FedAvg baseline + QEFA quality-aware)
- Coordination of training rounds
- Global model evaluation
- Metrics tracking and logging
"""

import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional
import numpy as np
from collections import OrderedDict
import copy
import sys
from pathlib import Path


class QualityScorer:
    """Simple quality scorer for QEFA aggregation"""
    def __init__(self, weights: Dict = None):
        self.weights = weights or {
            'stability': 0.25,
            'convergence': 0.25,
            'reliability': 0.25,
            'performance': 0.25
        }
    
    def score(self, quality_metadata: Dict) -> Dict:
        """Compute quality score from metadata"""
        import numpy as np
        components = {}

        #  Stability: inverse of loss variance (computed from trajectory) 
        loss_traj = quality_metadata.get('loss_trajectory') or []
        if len(loss_traj) >= 2:
            variance = float(np.var(loss_traj))
            components['stability'] = 1.0 / (1.0 + variance)
        elif 'loss_variance' in quality_metadata:
            components['stability'] = 1.0 / (1.0 + quality_metadata['loss_variance'])
        else:
            components['stability'] = 0.5

        #  Convergence: relative loss improvement over epochs 
        if len(loss_traj) >= 2:
            initial, final = loss_traj[0], loss_traj[-1]
            improvement = (initial - final) / max(initial, 1e-8)
            components['convergence'] = float(min(1.0, max(0.0, improvement)))
        elif 'loss_improvement' in quality_metadata:
            components['convergence'] = min(1.0, max(0.0, quality_metadata['loss_improvement']))
        else:
            components['convergence'] = 0.5

        #── Reliability: inverse of mean gradient norm 
        grad_norms = quality_metadata.get('gradient_norms') or []
        if grad_norms:
            mean_norm = float(np.mean(grad_norms))
            components['reliability'] = 1.0 / (1.0 + mean_norm / 10.0)
        elif 'gradient_norm' in quality_metadata:
            components['reliability'] = 1.0 / (1.0 + quality_metadata['gradient_norm'] / 10.0)
        else:
            components['reliability'] = 0.5

        #  Performance: training accuracy (0–1 scale)
        if 'final_accuracy' in quality_metadata:
            components['performance'] = float(quality_metadata['final_accuracy']) / 100.0
        elif 'accuracy' in quality_metadata:
            acc = quality_metadata['accuracy']
            components['performance'] = acc / 100.0 if acc > 1.0 else acc
        elif 'final_loss' in quality_metadata:
            components['performance'] = 1.0 / (1.0 + quality_metadata['final_loss'])
        elif 'loss' in quality_metadata:
            components['performance'] = 1.0 / (1.0 + quality_metadata['loss'])
        else:
            components['performance'] = 0.5
        
        # Weighted sum
        quality_score = sum(
            self.weights[k] * v 
            for k, v in components.items()
        )
        
        return {
            'quality_score': quality_score,
            'components': components
        }


class FederatedServer:
    """
    Federated Learning Server
    
    Responsible for:
    - Coordinating training rounds
    - Aggregating client models (FedAvg for baseline)
    - Evaluating global model
    - Tracking performance metrics
    
    Args:
        model: Global PyTorch model
        config: Server configuration
        device: Device to run on (cuda/cpu)
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Dict,
        device: torch.device
    ):
        self.model = model.to(device)
        self.config = config
        self.device = device
        
        # Training state
        self.current_round = 0
        self.num_rounds = config['federated']['num_rounds']
        
        # Aggregation strategy
        self.aggregation_config = config.get('aggregation', {'strategy': 'fedavg'})
        self.aggregation_strategy = self.aggregation_config.get('strategy', 'fedavg')
        
        # Quality scorer for QEFA
        if self.aggregation_strategy == 'qefa':
            quality_weights = self.aggregation_config.get('quality_weights', {
                'stability': 0.25,
                'convergence': 0.25,
                'reliability': 0.25,
                'performance': 0.25
            })
            self.quality_scorer = QualityScorer(weights=quality_weights)
            self.alpha_blend = self.aggregation_config.get('alpha_blend', 0.5)
        
        # Metrics tracking
        self.global_metrics = {
            'round': [],
            'train_loss': [],
            'train_accuracy': [],
            'test_loss': [],
            'test_accuracy': [],
            'client_weights': [],  # Track how much each client contributed
            'quality_scores': []   # Track quality scores (for QEFA)
        }
    
    def get_parameters(self) -> List[torch.Tensor]:
        """
        Get current global model parameters
        
        Returns:
            List of model parameter tensors
        """
        return [val.cpu().detach() for val in self.model.state_dict().values()]
    
    def set_parameters(self, parameters: List[torch.Tensor]):
        """
        Set global model parameters
        
        Args:
            parameters: List of model parameter tensors
        """
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: v for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)
    
    def aggregate_fedavg(
        self,
        client_parameters: List[List[torch.Tensor]],
        client_metrics: List[Dict]
    ) -> Tuple[List[torch.Tensor], Dict]:
        """
        FedAvg aggregation: Weighted average by dataset size
        
        Formula: w_i = n_i / sum(n_j)
        where n_i is the number of samples at client i
        
        Args:
            client_parameters: List of parameter lists from each client
            client_metrics: List of metrics from each client
        
        Returns:
            Tuple of (aggregated parameters, aggregation info)
        """
        # Compute weights based on dataset size (standard FedAvg)
        total_samples = sum(metrics['num_samples'] for metrics in client_metrics)
        weights = [metrics['num_samples'] / total_samples for metrics in client_metrics]
        
        # Aggregate parameters
        aggregated_params = []
        
        for param_idx in range(len(client_parameters[0])):
            # Weighted sum of this parameter across all clients
            weighted_param = sum(
                w * client_params[param_idx]
                for w, client_params in zip(weights, client_parameters)
            )
            aggregated_params.append(weighted_param)
        
        # Aggregation info for logging/explainability
        aggregation_info = {
            'strategy': 'fedavg',
            'client_weights': weights,
            'client_metrics': client_metrics,
            'total_samples': total_samples,
            'size_weights': weights  # Same as client_weights for FedAvg
        }
        
        return aggregated_params, aggregation_info
    
    def aggregate_qefa(
        self,
        client_parameters: List[List[torch.Tensor]],
        client_metrics: List[Dict]
    ) -> Tuple[List[torch.Tensor], Dict]:
        """
        QEFA aggregation: Quality-aware weighted average
        
        Formula: w_i = alpha * quality_i + (1-alpha) * size_i
        where quality_i is computed from training dynamics
        
        Args:
            client_parameters: List of parameter lists from each client
            client_metrics: List of metrics from each client (must contain quality_metadata)
        
        Returns:
            Tuple of (aggregated parameters, aggregation info)
        """
        num_clients = len(client_metrics)
        
        # 1. Compute size-based weights (normalized)
        total_samples = sum(metrics['num_samples'] for metrics in client_metrics)
        size_weights = np.array([metrics['num_samples'] / total_samples for metrics in client_metrics])
        
        # 2. Compute quality scores
        quality_results = []
        quality_scores_raw = []
        
        for i, metrics in enumerate(client_metrics):
            if 'quality_metadata' in metrics:
                quality_result = self.quality_scorer.score(metrics['quality_metadata'])
                quality_results.append(quality_result)
                quality_scores_raw.append(quality_result['quality_score'])
            else:
                # Fallback if no quality metadata
                quality_results.append({'quality_score': 0.5, 'components': {}})
                quality_scores_raw.append(0.5)
        
        # 3. Normalize quality scores to sum to 1
        quality_scores = np.array(quality_scores_raw)
        quality_weights = quality_scores / quality_scores.sum()
        
        # 4. Blend quality and size weights
        alpha = self.alpha_blend
        final_weights = alpha * quality_weights + (1 - alpha) * size_weights
        
        # 5. Aggregate parameters
        aggregated_params = []
        
        for param_idx in range(len(client_parameters[0])):
            # Weighted sum of this parameter across all clients
            weighted_param = sum(
                w * client_params[param_idx]
                for w, client_params in zip(final_weights, client_parameters)
            )
            aggregated_params.append(weighted_param)
        
        # 6. Aggregation info for logging/explainability
        aggregation_info = {
            'strategy': 'qefa',
            'client_weights': final_weights.tolist(),
            'size_weights': size_weights.tolist(),
            'quality_weights': quality_weights.tolist(),
            'quality_scores': quality_scores_raw,
            'quality_details': quality_results,
            'alpha_blend': alpha,
            'client_metrics': client_metrics,
            'total_samples': total_samples
        }
        
        return aggregated_params, aggregation_info
    
    def train_round(
        self,
        clients: List,
        round_num: int
    ) -> Dict:
        """
        Execute one round of federated training
        
        Args:
            clients: List of FederatedClient instances
            round_num: Current round number
        
        Returns:
            Dictionary containing round metrics
        """
        print(f"\n{'='*60}")
        print(f"Round {round_num + 1}/{self.num_rounds}")
        print(f"{'='*60}")
        
        # 1. Send global model to all clients
        global_params = self.get_parameters()
        for client in clients:
            client.set_parameters(global_params)
        
        # 2. Local training at each client
        client_metrics = []
        client_parameters = []
        
        for client in clients:
            print(f"\n📱 Client {client.client_id} training...")
            metrics = client.train()
            
            print(f"  ├─ Samples: {metrics['num_samples']}")
            print(f"  ├─ Loss: {metrics['loss']:.4f}")
            print(f"  └─ Accuracy: {metrics['accuracy']:.2f}%")
            
            client_metrics.append(metrics)
            client_parameters.append(client.get_parameters())
        
        # 3. Aggregate models
        if self.aggregation_strategy == 'qefa':
            aggregated_params, agg_info = self.aggregate_qefa(
                client_parameters,
                client_metrics
            )
        else:
            aggregated_params, agg_info = self.aggregate_fedavg(
                client_parameters,
                client_metrics
            )
        
        # 4. Update global model
        self.set_parameters(aggregated_params)
        
        # 5. Compute round metrics
        round_metrics = {
            'round': round_num,
            'client_metrics': client_metrics,
            'aggregation_info': agg_info,
            'avg_train_loss': np.mean([m['loss'] for m in client_metrics]),
            'avg_train_accuracy': np.mean([m['accuracy'] for m in client_metrics])
        }
        
        # Print aggregation info
        if self.aggregation_strategy == 'qefa':
            print(f"\n🔄 Aggregation (QEFA - Quality-Aware, α={agg_info['alpha_blend']}):")
            for i in range(len(client_metrics)):
                print(f"  Client {i}:")
                print(f"    ├─ Final Weight: {agg_info['client_weights'][i]:.3f}")
                print(f"    ├─ Quality Score: {agg_info['quality_scores'][i]:.3f}")
                print(f"    ├─ Size Weight: {agg_info['size_weights'][i]:.3f}")
                print(f"    └─ Samples: {client_metrics[i]['num_samples']}")
                
                # Print quality components
                if 'quality_details' in agg_info and i < len(agg_info['quality_details']):
                    components = agg_info['quality_details'][i].get('components', {})
                    if components:
                        print(f"       Quality Breakdown:")
                        for comp, val in components.items():
                            print(f"         • {comp.capitalize()}: {val:.3f}")
        else:
            print(f"\n🔄 Aggregation (FedAvg - Size-Based Weighting):")
            for i, (weight, metrics) in enumerate(zip(agg_info['client_weights'], client_metrics)):
                print(f"  Client {i}: Weight = {weight:.3f} ({metrics['num_samples']} samples)")
        
        return round_metrics
    
    def evaluate(self, test_loader) -> Dict:
        """
        Evaluate global model on test data
        
        Args:
            test_loader: DataLoader for test data
        
        Returns:
            Dictionary containing evaluation metrics
        """
        self.model.eval()
        
        criterion = nn.CrossEntropyLoss()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        avg_loss = total_loss / len(test_loader)
        accuracy = 100.0 * correct / total
        
        return {
            'test_loss': avg_loss,
            'test_accuracy': accuracy,
            'num_test_samples': total
        }
    
    def save_model(self, save_path: str):
        """
        Save global model checkpoint
        
        Args:
            save_path: Path to save the model
        """
        torch.save({
            'round': self.current_round,
            'model_state_dict': self.model.state_dict(),
            'metrics': self.global_metrics
        }, save_path)
        print(f"💾 Model saved to {save_path}")
    
    def get_metrics(self) -> Dict:
        """
        Get all tracked metrics
        
        Returns:
            Dictionary containing all metrics
        """
        return self.global_metrics


if __name__ == "__main__":
    print(" Server module loaded successfully!")
