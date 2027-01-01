"""
Federated Learning Client Implementation

Handles local training for each client in the federated learning setup.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple
import copy
from collections import OrderedDict


class FederatedClient:
    """
    Federated Learning Client
    
    Responsible for:
    - Local model training
    - Computing local updates
    - Tracking training metrics
    
    Args:
        client_id: Unique identifier for the client
        model: PyTorch model
        train_loader: DataLoader for training data
        config: Training configuration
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
        self.client_id = client_id
        self.model = model.to(device)
        self.train_loader = train_loader
        self.config = config
        self.device = device
        
        # Training configuration
        training_config = config['training']
        self.local_epochs = training_config['local_epochs']
        self.learning_rate = training_config['learning_rate']
        
        # Setup optimizer
        if training_config['optimizer'] == 'sgd':
            self.optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=self.learning_rate,
                momentum=training_config.get('momentum', 0.9),
                weight_decay=training_config.get('weight_decay', 0.0)
            )
        elif training_config['optimizer'] == 'adam':
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=training_config.get('weight_decay', 0.0)
            )
        else:
            raise ValueError(f"Unknown optimizer: {training_config['optimizer']}")
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Metrics tracking
        self.training_metrics = {
            'loss_history': [],
            'accuracy_history': [],
            'num_samples': len(train_loader.dataset)
        }
    
    def set_parameters(self, parameters: List[torch.Tensor]):
        """
        Set model parameters from server
        
        Args:
            parameters: List of model parameter tensors
        """
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: v for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)
    
    def get_parameters(self) -> List[torch.Tensor]:
        """
        Get current model parameters
        
        Returns:
            List of model parameter tensors
        """
        return [val.cpu().detach() for val in self.model.state_dict().values()]
    
    def train(self) -> Dict:
        """
        Train the model locally for specified number of epochs
        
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
            
            for batch_idx, (images, labels) in enumerate(self.train_loader):
                images, labels = images.to(self.device), labels.to(self.device)
                
                # Forward pass
                self.optimizer.zero_grad()
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Backward pass
                loss.backward()
                
                # Compute gradient norm for quality assessment
                grad_norm = 0.0
                for param in self.model.parameters():
                    if param.grad is not None:
                        grad_norm += param.grad.data.norm(2).item() ** 2
                grad_norm = grad_norm ** 0.5
                batch_grad_norms.append(grad_norm)
                
                self.optimizer.step()
                
                # Track metrics
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
            
            # Epoch metrics
            avg_loss = total_loss / len(self.train_loader)
            accuracy = 100.0 * correct / total
            avg_grad_norm = sum(batch_grad_norms) / len(batch_grad_norms) if batch_grad_norms else 0.0
            
            epoch_losses.append(avg_loss)
            epoch_accuracies.append(accuracy)
            epoch_gradient_norms.append(avg_grad_norm)
        
        # Update training history
        self.training_metrics['loss_history'].extend(epoch_losses)
        self.training_metrics['accuracy_history'].extend(epoch_accuracies)
        
        # Return metrics for this training round (including quality metadata)
        return {
            'client_id': self.client_id,
            'num_samples': self.training_metrics['num_samples'],
            'loss': epoch_losses[-1],
            'accuracy': epoch_accuracies[-1],
            'loss_history': epoch_losses,
            'accuracy_history': epoch_accuracies,
            # Quality assessment metadata (for QEFA scorer)
            'quality_metadata': {
                'loss_trajectory': epoch_losses,
                'gradient_norms': epoch_gradient_norms,
                'final_loss': epoch_losses[-1],
                'final_accuracy': epoch_accuracies[-1]
            }
        }
    
    def evaluate(self, test_loader: DataLoader) -> Dict:
        """
        Evaluate model on test data
        
        Args:
            test_loader: DataLoader for test data
        
        Returns:
            Dictionary containing evaluation metrics
        """
        self.model.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        avg_loss = total_loss / len(test_loader)
        accuracy = 100.0 * correct / total
        
        return {
            'client_id': self.client_id,
            'test_loss': avg_loss,
            'test_accuracy': accuracy,
            'num_test_samples': total
        }
    
    def get_training_metrics(self) -> Dict:
        """
        Get complete training metrics history
        
        Returns:
            Dictionary containing all training metrics
        """
        return self.training_metrics


def create_clients(
    model: nn.Module,
    client_datasets: List,
    config: Dict,
    device: torch.device
) -> List[FederatedClient]:
    """
    Create federated learning clients
    
    Args:
        model: Base PyTorch model
        client_datasets: List of datasets for each client
        config: Configuration dictionary
        device: Device to train on
    
    Returns:
        List of FederatedClient instances
    """
    from data.data_loader import get_data_loaders
    
    clients = []
    batch_size = config['training']['batch_size']
    
    for client_id, dataset in enumerate(client_datasets):
        # Create data loader for this client
        train_loader = get_data_loaders(dataset, batch_size, shuffle=True)
        
        # Create client with a copy of the model
        client_model = copy.deepcopy(model)
        client = FederatedClient(
            client_id=client_id,
            model=client_model,
            train_loader=train_loader,
            config=config,
            device=device
        )
        
        clients.append(client)
    
    return clients


if __name__ == "__main__":
    print("✅ Client module loaded successfully!")
