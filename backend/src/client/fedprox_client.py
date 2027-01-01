"""
FedProx Client Implementation

Extends FederatedClient with a proximal term in the local objective:
    L_fedprox = L_local + (mu/2) * ||w - w_global||^2

This limits how far local updates can drift from the global model,
which helps with non-IID data and system heterogeneity.

Reference: Li et al., "Federated Optimization in Heterogeneous Networks" (2020)
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List
import copy
from collections import OrderedDict

from .federated_client import FederatedClient


class FedProxClient(FederatedClient):
    """
    FedProx Client - adds proximal regularization to local training

    The proximal term penalizes local model drift from the global model:
        L_total = L_CE + (mu/2) * ||w_local - w_global||^2

    Args:
        client_id: Unique identifier for the client
        model: PyTorch model
        train_loader: DataLoader for training data
        config: Training configuration (must include training.mu)
        device: Device to train on (cuda/cpu)
    """

    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        train_loader: DataLoader,
        config: Dict,
        device: torch.device
    ):
        super().__init__(client_id, model, train_loader, config, device)

        # Proximal term coefficient
        training_config = config['training']
        self.mu = training_config.get('mu', 0.1)

        # Store a copy of global model parameters for the proximal term
        # Updated each round via set_parameters()
        self.global_params = None

    def set_parameters(self, parameters: List[torch.Tensor]):
        """
        Set model parameters from server and update global params reference.
        """
        super().set_parameters(parameters)
        # Store only learnable parameters (model.parameters()) for the proximal term.
        # Cannot use the raw `parameters` list here because it comes from state_dict().values()
        # which includes non-learnable buffers (BatchNorm running_mean/var) — zipping those
        # against model.parameters() causes size mismatches on architectures with BatchNorm.
        self.global_params = [p.clone().detach().to(self.device)
                              for p in self.model.parameters()]

    def train(self) -> Dict:
        """
        Train locally with FedProx proximal term added to loss.

        Returns:
            Dictionary containing training metrics and quality metadata
        """
        self.model.train()

        epoch_losses = []
        epoch_accuracies = []
        epoch_gradient_norms = []

        for epoch in range(self.local_epochs):
            total_loss = 0.0
            correct = 0
            total = 0
            batch_grad_norms = []

            for images, labels in self.train_loader:
                images, labels = images.to(self.device), labels.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(images)

                # Standard cross-entropy loss
                ce_loss = self.criterion(outputs, labels)

                # Proximal term: (mu/2) * ||w_local - w_global||^2
                prox_loss = torch.tensor(0.0, device=self.device)
                if self.global_params is not None:
                    for local_param, global_param in zip(
                        self.model.parameters(), self.global_params
                    ):
                        prox_loss += torch.sum((local_param - global_param) ** 2)
                    prox_loss = (self.mu / 2.0) * prox_loss

                loss = ce_loss + prox_loss
                loss.backward()

                # Gradient norm for quality metadata
                grad_norm = 0.0
                for param in self.model.parameters():
                    if param.grad is not None:
                        grad_norm += param.grad.data.norm(2).item() ** 2
                grad_norm = grad_norm ** 0.5
                batch_grad_norms.append(grad_norm)

                self.optimizer.step()

                # Track metrics (use CE loss only for fair comparison)
                total_loss += ce_loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            avg_loss = total_loss / len(self.train_loader)
            accuracy = 100.0 * correct / total
            avg_grad_norm = sum(batch_grad_norms) / len(batch_grad_norms) if batch_grad_norms else 0.0

            epoch_losses.append(avg_loss)
            epoch_accuracies.append(accuracy)
            epoch_gradient_norms.append(avg_grad_norm)

        self.training_metrics['loss_history'].extend(epoch_losses)
        self.training_metrics['accuracy_history'].extend(epoch_accuracies)

        return {
            'client_id': self.client_id,
            'num_samples': self.training_metrics['num_samples'],
            'loss': epoch_losses[-1],
            'accuracy': epoch_accuracies[-1],
            'loss_history': epoch_losses,
            'accuracy_history': epoch_accuracies,
            'quality_metadata': {
                'loss_trajectory': epoch_losses,
                'gradient_norms': epoch_gradient_norms,
                'final_loss': epoch_losses[-1],
                'final_accuracy': epoch_accuracies[-1]
            }
        }


def create_fedprox_clients(
    model: nn.Module,
    client_datasets,
    config: Dict,
    device: torch.device
) -> List[FedProxClient]:
    """
    Create FedProx clients

    Args:
        model: Base PyTorch model
        client_datasets: List of datasets for each client
        config: Configuration dictionary (training.mu required)
        device: Device to train on

    Returns:
        List of FedProxClient instances
    """
    from data.data_loader import get_data_loaders

    clients = []
    batch_size = config['training']['batch_size']

    for client_id, dataset in enumerate(client_datasets):
        train_loader = get_data_loaders(dataset, batch_size, shuffle=True)
        client_model = copy.deepcopy(model)
        client = FedProxClient(
            client_id=client_id,
            model=client_model,
            train_loader=train_loader,
            config=config,
            device=device
        )
        clients.append(client)

    return clients


if __name__ == "__main__":
    print("FedProx client module loaded successfully!")
