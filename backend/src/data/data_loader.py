"""
Data loading and partitioning utilities for Federated Learning

Handles:
- Dataset loading (MNIST, CIFAR-10, Fashion-MNIST)
- Non-IID data partitioning
- Noise injection for quality simulation
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision import datasets, transforms
from typing import List, Tuple, Dict
import os


class NoisyDataset(Dataset):
    """
    Wrapper dataset that injects label noise
    
    Args:
        dataset: Original dataset
        noise_rate: Fraction of labels to corrupt (0.0 to 1.0)
        num_classes: Number of classes for random relabeling
    """
    
    def __init__(self, dataset, noise_rate=0.0, num_classes=10):
        self.dataset = dataset
        self.noise_rate = noise_rate
        self.num_classes = num_classes
        
        # Generate noise mask (which samples to corrupt)
        self.noise_mask = np.random.random(len(dataset)) < noise_rate
        
        # Generate random labels for noisy samples
        self.noisy_labels = np.random.randint(0, num_classes, len(dataset))
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        
        # Apply noise if this sample is in the noise mask
        if self.noise_mask[idx]:
            label = self.noisy_labels[idx]
        
        return image, label


def load_dataset(dataset_name: str, data_dir: str = "./data") -> Tuple[Dataset, Dataset]:
    """
    Load train and test datasets
    
    Args:
        dataset_name: Name of dataset (mnist, cifar10, fashion_mnist)
        data_dir: Directory to store/load data
    
    Returns:
        Tuple of (train_dataset, test_dataset)
    """
    os.makedirs(data_dir, exist_ok=True)
    
    if dataset_name == "mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        train_dataset = datasets.MNIST(
            data_dir, train=True, download=True, transform=transform
        )
        test_dataset = datasets.MNIST(
            data_dir, train=False, download=True, transform=transform
        )
    
    elif dataset_name == "fashion_mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        
        train_dataset = datasets.FashionMNIST(
            data_dir, train=True, download=True, transform=transform
        )
        test_dataset = datasets.FashionMNIST(
            data_dir, train=False, download=True, transform=transform
        )
    
    elif dataset_name == "cifar10":
        transform_train = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        train_dataset = datasets.CIFAR10(
            data_dir, train=True, download=True, transform=transform_train
        )
        test_dataset = datasets.CIFAR10(
            data_dir, train=False, download=True, transform=transform_test
        )
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return train_dataset, test_dataset


def partition_data_non_iid(
    dataset: Dataset,
    num_clients: int,
    client_data_sizes: List[int],
    alpha: float = 0.5,
    num_classes: int = 10
) -> List[List[int]]:
    """
    Partition data in a non-IID manner using Dirichlet distribution
    
    This creates realistic heterogeneity where each client has:
    - Different number of samples
    - Different class distributions
    
    Args:
        dataset: PyTorch dataset to partition
        num_clients: Number of clients
        client_data_sizes: List of desired data sizes per client
        alpha: Dirichlet distribution parameter (lower = more skewed)
        num_classes: Number of classes in the dataset
    
    Returns:
        List of lists containing sample indices for each client
    """
    # Get all labels
    if hasattr(dataset, 'targets'):
        labels = np.array(dataset.targets)
    elif hasattr(dataset, 'labels'):
        labels = np.array(dataset.labels)
    else:
        labels = np.array([dataset[i][1] for i in range(len(dataset))])
    
    # Group indices by class
    class_indices = [np.where(labels == i)[0] for i in range(num_classes)]
    
    # Shuffle within each class
    for indices in class_indices:
        np.random.shuffle(indices)
    
    # Generate Dirichlet distribution for each client
    client_indices = [[] for _ in range(num_clients)]
    
    for class_idx in range(num_classes):
        # Sample from Dirichlet distribution
        proportions = np.random.dirichlet(alpha * np.ones(num_clients))
        
        # Normalize proportions to match desired client sizes
        proportions = np.array([
            proportions[i] * client_data_sizes[i] / sum(client_data_sizes)
            for i in range(num_clients)
        ])
        proportions = proportions / proportions.sum()
        
        # Split class indices according to proportions
        splits = (proportions * len(class_indices[class_idx])).astype(int)
        splits[-1] = len(class_indices[class_idx]) - splits[:-1].sum()  # Adjust last split
        
        # Assign to clients
        start_idx = 0
        for client_id in range(num_clients):
            end_idx = start_idx + splits[client_id]
            client_indices[client_id].extend(class_indices[class_idx][start_idx:end_idx])
            start_idx = end_idx
    
    # Trim/pad to exact client_data_sizes
    for client_id in range(num_clients):
        np.random.shuffle(client_indices[client_id])
        if len(client_indices[client_id]) > client_data_sizes[client_id]:
            client_indices[client_id] = client_indices[client_id][:client_data_sizes[client_id]]
    
    return client_indices


def create_client_datasets(
    config: Dict
) -> Tuple[List[Dataset], Dataset, Dict]:
    """
    Create datasets for all clients and global test set
    
    Args:
        config: Configuration dictionary
    
    Returns:
        Tuple of (list of client datasets, test dataset, metadata)
    """
    data_config = config['data']
    
    # Load base dataset
    train_dataset, test_dataset = load_dataset(
        data_config['dataset'],
        data_config['data_dir']
    )
    
    num_clients = config['federated']['num_clients']
    client_data_sizes = data_config['client_data_sizes']
    
    # Ensure client_data_sizes matches num_clients
    if len(client_data_sizes) < num_clients:
        # Extend with last value
        client_data_sizes = client_data_sizes + [client_data_sizes[-1]] * (num_clients - len(client_data_sizes))
    client_data_sizes = client_data_sizes[:num_clients]
    
    # Partition data
    if data_config['non_iid']:
        client_indices = partition_data_non_iid(
            train_dataset,
            num_clients,
            client_data_sizes,
            alpha=data_config['alpha'],
            num_classes=config['model']['num_classes']
        )
    else:
        # IID partitioning (for ablation studies)
        total_samples = sum(client_data_sizes)
        all_indices = np.random.permutation(len(train_dataset))[:total_samples]
        
        client_indices = []
        start_idx = 0
        for size in client_data_sizes:
            client_indices.append(all_indices[start_idx:start_idx + size].tolist())
            start_idx += size
    
    # Create client datasets
    client_datasets = []
    noise_config = data_config.get('inject_noise', {'enabled': False})
    
    for client_id in range(num_clients):
        # Create subset
        subset = Subset(train_dataset, client_indices[client_id])
        
        # Apply noise if configured
        if noise_config.get('enabled', False):
            noise_rates = noise_config.get('noise_rates', [0.0] * num_clients)
            noise_rate = noise_rates[client_id] if client_id < len(noise_rates) else 0.0
            
            subset = NoisyDataset(
                subset,
                noise_rate=noise_rate,
                num_classes=config['model']['num_classes']
            )
        
        client_datasets.append(subset)
    
    # Compute metadata for analysis
    metadata = {
        'num_clients': num_clients,
        'client_data_sizes': [len(ds) for ds in client_datasets],
        'total_train_samples': sum(len(ds) for ds in client_datasets),
        'test_samples': len(test_dataset),
        'non_iid': data_config['non_iid'],
        'alpha': data_config.get('alpha', None),
        'noise_rates': noise_config.get('noise_rates', [0.0] * num_clients) if noise_config.get('enabled') else [0.0] * num_clients
    }
    
    return client_datasets, test_dataset, metadata


def get_data_loaders(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = True
) -> DataLoader:
    """
    Create DataLoader for a dataset
    
    Args:
        dataset: PyTorch dataset
        batch_size: Batch size
        shuffle: Whether to shuffle data
    
    Returns:
        DataLoader
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,  # Set to 0 for Windows compatibility
        pin_memory=True
    )


if __name__ == "__main__":
    # Test data partitioning
    print("Testing data partitioning...")
    
    test_config = {
        'federated': {'num_clients': 2},
        'data': {
            'dataset': 'mnist',
            'data_dir': './data',
            'non_iid': True,
            'alpha': 0.5,
            'client_data_sizes': [1000, 5000],
            'inject_noise': {
                'enabled': True,
                'noise_rates': [0.0, 0.25]
            }
        },
        'model': {'num_classes': 10}
    }
    
    client_datasets, test_dataset, metadata = create_client_datasets(test_config)
    
    print("\n📊 Dataset Metadata:")
    for key, value in metadata.items():
        print(f"  {key}: {value}")
    
    print("\n✅ Data partitioning test passed!")
