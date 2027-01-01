"""
Model package initialization
"""

from .simple_cnn import SimpleCNN, count_parameters
from .cifar_cnn  import ResNet9


def get_model(config):
    """Factory — routes to correct architecture based on config."""
    mc   = config['model']
    arch = mc['architecture']

    if arch == 'simple_cnn':
        return SimpleCNN(
            input_channels=mc['input_channels'],
            num_classes=mc['num_classes'],
        )
    elif arch == 'resnet9':
        return ResNet9(
            input_channels=mc['input_channels'],
            num_classes=mc['num_classes'],
        )
    else:
        raise ValueError(f"Unknown architecture: {arch}")


__all__ = ['SimpleCNN', 'ResNet9', 'get_model', 'count_parameters']
