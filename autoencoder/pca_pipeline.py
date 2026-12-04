import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA


class PCAAutoencoder(nn.Module):
    """
    linear autoencoder using PCA .
    """

    def __init__(self, n_components: int = 2):
        super().__init__()
        self.n_components = n_components
        self.register_buffer("mean", torch.empty(0))
        self.register_buffer("components", torch.empty(0))

    def fit(self, train_loader) -> "PCAAutoencoder":
        X_train = torch.cat([x for x, _ in train_loader], dim=0).cpu().numpy()

        pca = PCA(n_components=self.n_components)
        pca.fit(X_train)

        self.mean = torch.tensor(pca.mean_, dtype=torch.float32)
        self.components = torch.tensor(pca.components_, dtype=torch.float32)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_centered = x - self.mean
        z = x_centered @ self.components.T
        x_hat = z @ self.components + self.mean
        return x_hat