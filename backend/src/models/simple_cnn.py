"""
Simple CNN Model for MNIST/Fashion-MNIST
Used as the baseline model for federated learning experiments
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    Simple CNN architecture for image classification.
    
    Architecture:
        - Conv1: 1/3 -> 32 channels, 5x5 kernel
        - Conv2: 32 -> 64 channels, 5x5 kernel
        - FC1: 1024 -> 512
        - FC2: 512 -> num_classes
    
    Args:
        input_channels (int): Number of input channels (1 for grayscale, 3 for RGB)
        num_classes (int): Number of output classes
    """
    
    def __init__(self, input_channels=1, num_classes=10):
        super(SimpleCNN, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        
        # Max pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Fully connected layers
        # For 28x28 input: after 2 pools -> 7x7 spatial dimensions
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, num_classes)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x (torch.Tensor): Input tensor [batch_size, channels, height, width]
        
        Returns:
            torch.Tensor: Output logits [batch_size, num_classes]
        """
        # Conv block 1: Conv -> ReLU -> Pool
        x = self.pool(F.relu(self.conv1(x)))
        
        # Conv block 2: Conv -> ReLU -> Pool
        x = self.pool(F.relu(self.conv2(x)))
        
        # Flatten for fully connected layers
        x = x.view(-1, 64 * 7 * 7)
        
        # FC block 1: Linear -> ReLU -> Dropout
        x = self.dropout(F.relu(self.fc1(x)))
        
        # FC block 2: Linear (output)
        x = self.fc2(x)
        
        return x


def get_model(config):
    """
    Factory function to create model based on configuration
    
    Args:
        config (dict): Configuration dictionary
    
    Returns:
        nn.Module: PyTorch model
    """
    model_config = config['model']
    architecture = model_config['architecture']
    
    if architecture == 'simple_cnn':
        return SimpleCNN(
            input_channels=model_config['input_channels'],
            num_classes=model_config['num_classes']
        )
    else:
        raise ValueError(f"Unknown architecture: {architecture}")


def count_parameters(model):
    """
    Count the number of trainable parameters in a model
    
    Args:
        model (nn.Module): PyTorch model
    
    Returns:
        int: Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the model
    print("Testing SimpleCNN model...")
    
    # Create model
    model = SimpleCNN(input_channels=1, num_classes=10)
    print(f"Model created with {count_parameters(model):,} trainable parameters")
    
    # Test forward pass
    batch_size = 4
    dummy_input = torch.randn(batch_size, 1, 28, 28)
    output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print("✅ Model test passed!")
