"""
Client package initialization
"""

from .federated_client import FederatedClient, create_clients
from .fedprox_client import FedProxClient, create_fedprox_clients

__all__ = ['FederatedClient', 'create_clients', 'FedProxClient', 'create_fedprox_clients']
