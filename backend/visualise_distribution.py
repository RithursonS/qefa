import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import sys
sys.path.insert(0, './src')
from data.data_loader import create_client_datasets

# MNIST
config = {
    'federated': {'num_clients': 2},
    'data': {
        'dataset': 'mnist',
        'data_dir': './data',
        'non_iid': True,
        'alpha': 0.1,
        'client_data_sizes': [1000, 5000],
        'inject_noise': {'enabled': False, 'noise_rates': [0.0, 0.0]}
    },
    'model': {'num_classes': 10},
    'training': {'batch_size': 32}
}

client_datasets, _, _ = create_client_datasets(config)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle('MNIST — Class Distribution per Client (Non-IID, α=0.1)', fontsize=13)
for i, ds in enumerate(client_datasets):
    labels = [ds[j][1] for j in range(len(ds))]
    counts = Counter(labels)
    axes[i].bar(counts.keys(), counts.values(), color='steelblue')
    axes[i].set_title(f'Client {i} — {len(ds)} samples')
    axes[i].set_xlabel('Digit Class')
    axes[i].set_ylabel('Sample Count')
    axes[i].set_xticks(range(10))
plt.tight_layout()
plt.savefig('mnist_distribution.png', dpi=150)
print("Saved mnist_distribution.png")

# CIFAR-10
config['data']['dataset'] = 'cifar10'
config['data']['client_data_sizes'] = [5000, 20000]

client_datasets, _, _ = create_client_datasets(config)

CLASSES = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle('CIFAR-10 — Class Distribution per Client (Non-IID, α=0.1)', fontsize=13)
for i, ds in enumerate(client_datasets):
    labels = [ds[j][1] for j in range(len(ds))]
    counts = Counter(labels)
    axes[i].bar([CLASSES[k] for k in counts.keys()], counts.values(), color='coral')
    axes[i].set_title(f'Client {i} — {len(ds)} samples')
    axes[i].set_xlabel('Class')
    axes[i].set_ylabel('Sample Count')
    axes[i].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('cifar_distribution.png', dpi=150)
print("Saved cifar_distribution.png")
