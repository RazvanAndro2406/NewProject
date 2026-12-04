import copy
import sys
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve
)
from torch.utils.data import DataLoader, TensorDataset
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
from utils.logger.text_logger import TextLogger


def prepare_dataloaders(
    df: pd.DataFrame,
    val_class0_count: int,
    test_class0_count: int,
    val_class1_ratio: float = 0.5,
    chronological_class0: bool = True,
    batch_size: int = 128,
    random_state: int = 42,
    initial_scalling: bool = False,
    pca: bool = False,
    number_features: int = 32
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Splits embeddings into Train (Class 0 only), Val (mixed), and Test (mixed),
    and returns PyTorch DataLoaders without additional scaling.

    Args:
        df: Aligned DataFrame containing 'date', 'label', and embedding columns.
        val_class0_count: Number of Class 0 samples to place in Validation.
        test_class0_count: Number of Class 0 samples to place in Test.
        val_class1_ratio: Fraction of Class 1 samples placed in Validation (chronological).
        chronological_class0: If True, takes the last N Class 0 samples for Val/Test.
                              If False, samples Class 0 uniformly across the timeline.
        batch_size: Mini-batch size for DataLoaders.
        random_state: Seed for reproducibility when chronological_class0=False.
        initial_scalling: if set to True, applies a scalling on the initial embeddings
    """
    feature_cols = [c for c in df.columns if c not in ("date", "label")]
    rng = np.random.default_rng(random_state)

    df_0 = df[df["label"] == 0].reset_index(drop=True)
    df_1 = df[df["label"] == 1].reset_index(drop=True)

    if len(df_0) <= (val_class0_count + test_class0_count):
        raise ValueError("Not enough Class 0 samples for the requested Val/Test sizes.")

    # 1. Split Class 0
    if chronological_class0:
        n_train_0 = len(df_0) - val_class0_count - test_class0_count
        train_0 = df_0.iloc[:n_train_0]
        val_0 = df_0.iloc[n_train_0 : n_train_0 + val_class0_count]
        test_0 = df_0.iloc[n_train_0 + val_class0_count :]
    else:
        idx_0 = rng.permutation(len(df_0))
        test_0 = df_0.iloc[idx_0[:test_class0_count]]
        val_0 = df_0.iloc[idx_0[test_class0_count : test_class0_count + val_class0_count]]
        train_0 = df_0.iloc[idx_0[test_class0_count + val_class0_count :]]

    # 2. Split ALL Class 1 chronologically between Validation and Test
    n_val_1 = int(len(df_1) * val_class1_ratio)
    val_1 = df_1.iloc[:n_val_1]
    test_1 = df_1.iloc[n_val_1:]

    # 3. Combine into Train, Val, Test arrays
    X_train = train_0[feature_cols].values
    y_train = train_0["label"].values

    val_df = pd.concat([val_0, val_1], ignore_index=True)
    X_val = val_df[feature_cols].values
    y_val = val_df["label"].values

    test_df = pd.concat([test_0, test_1], ignore_index=True)
    X_test = test_df[feature_cols].values
    y_test = test_df["label"].values

    if pca:
        pca = PCA(n_components=number_features, random_state=random_state)
        X_train = pca.fit_transform(X_train)
        #X_val = pca.transform(X_val)
        #X_test = pca.transform(X_test)

    #I do this because the embeddings were to small and I had problems with very low numbers 1e-5
    if initial_scalling:
        global_scale = float(X_train.std())
        X_train = X_train / global_scale
        X_val = X_val / global_scale
        X_test = X_test / global_scale

    # 4. Build TensorDatasets and DataLoaders
    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    val_ds = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long),
    )
    test_ds = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )

    #this is for reproducibility
    g = torch.Generator()
    g.manual_seed(42)

    #drop the last batch if it only has one instance because 
    #DenseAutoencoder has BatchNorm1d which breaks for batches of size 1
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=(len(train_ds) % batch_size == 1),generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

class DenseAutoencoder(nn.Module):
    """
    Symmetric Dense Autoencoder for fixed-size embeddings.
    Default bottleneck: 256 -> 128 -> 64 -> 32 -> 16 -> 32 -> 64 -> 128 -> 256.
    """

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dims: Tuple[int, ...] = (128, 64, 32, 16),
        dropout: float = 0.1,
    ):
        super().__init__()

        if isinstance(hidden_dims, int):
            hidden_dims = (hidden_dims,)

        enc_layers: List[nn.Module] = []
        in_d = input_dim

        for out_d in hidden_dims:
            enc_layers.extend([
                nn.Linear(in_d, out_d),
                nn.BatchNorm1d(out_d),
                nn.LeakyReLU(0.1),
                nn.Dropout(dropout),
            ])
            in_d = out_d
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers: List[nn.Module] = []
        rev_dims = list(reversed(hidden_dims[:-1])) + [input_dim]
        for i, out_d in enumerate(rev_dims):
            dec_layers.append(nn.Linear(in_d, out_d))
            if i < len(rev_dims) - 1:
                dec_layers.extend([
                    nn.BatchNorm1d(out_d),
                    nn.LeakyReLU(0.1),
                    nn.Dropout(dropout),
                ])
            in_d = out_d
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

class DenseAE2(nn.Module):
    """
    Dense Autoencoder with only one hidden layer (Linear -> ReLU -> Linear) with no BatchNorm or Dropout.
    """

    def __init__(self, input_dim: int = 256, latent_dim: int = 2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
            #nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))
    
class TopKSparseAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim: int = 256,
        latent_dim: int = 512,
        k: int = 8,
    ):
        """
        Overcomplete Top-K Sparse Autoencoder

        Args:
            input_dim: Dimension of input embeddings (256, or 32 if using PCA).
            latent_dim: Width of the sparse dictionary (e.g., 2x input_dim = 512).
            k: Number of active latent neurons kept per sample (all others are exact 0.0).
        """
        super().__init__()
        if k > latent_dim:
            raise ValueError(f"k ({k}) cannot be larger than latent_dim ({latent_dim}).")

        self.k = k
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)

        # Keep only the top-k largest activations per sample; zero out the rest
        topk_vals, topk_idx = torch.topk(z, k=self.k, dim=1)
        z_sparse = torch.zeros_like(z).scatter_(1, topk_idx, topk_vals)

        x_hat = self.decoder(z_sparse)
        return x_hat

import torch.nn.functional as F

class TopKSparseAutoencoder2(nn.Module):
    """
    Top-K Sparse Autoencoder with dead-neuron mitigation:
      - Pre-encoder centering via shared decoder bias (b_dec)
      - Unit-norm decoder columns (prevents a few neurons from dominating)
      - AuxK auxiliary loss to revive dead neurons using residual reconstruction error
    """

    def __init__(
        self,
        input_dim: int = 256,
        latent_dim: int = 512,
        k: int = 4,
        k_aux: int = 32,
        aux_alpha: float = 1 / 32,
        dead_steps_threshold: int = 100,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.k = k
        self.k_aux = k_aux
        self.aux_alpha = aux_alpha
        self.dead_steps_threshold = dead_steps_threshold

        self.b_dec = nn.Parameter(torch.zeros(input_dim))
        self.encoder = nn.Linear(input_dim, latent_dim, bias=True)
        self.decoder = nn.Linear(latent_dim, input_dim, bias=False)

        # Initialize decoder columns to unit norm and tie encoder weights at init
        self.normalize_decoder()
        with torch.no_grad():
            self.encoder.weight.copy_(self.decoder.weight.T)
            self.encoder.bias.zero_()

        self.register_buffer("steps_since_active", torch.zeros(latent_dim, dtype=torch.long))
        self.last_aux_loss = None

    @torch.no_grad()
    def init_b_dec(self, train_loader) -> None:
        """Initialize decoder bias to the mean of normal training embeddings."""
        X_all = torch.cat([x for x, _ in train_loader], dim=0)
        self.b_dec.copy_(X_all.mean(dim=0).to(self.b_dec.device))

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Keep every dictionary atom (column of decoder.weight) at unit L2 norm."""
        self.decoder.weight.data = F.normalize(self.decoder.weight.data, p=2, dim=0)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pre_acts = self.encoder(x - self.b_dec)
        topk_vals, topk_idx = torch.topk(pre_acts, k=self.k, dim=1)
        z = torch.zeros_like(pre_acts).scatter_(1, topk_idx, F.relu(topk_vals))
        return z, pre_acts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z, pre_acts = self.encode(x)
        x_hat = self.decoder(z) + self.b_dec

        if self.training:
            # Track how many batches each neuron has been inactive
            fired = (z > 0).any(dim=0)
            self.steps_since_active = torch.where(
                fired,
                torch.zeros_like(self.steps_since_active),
                self.steps_since_active + 1,
            )

            # AuxK loss: reconstruct residual error using only dead neurons
            dead_mask = self.steps_since_active >= self.dead_steps_threshold
            num_dead = int(dead_mask.sum().item())

            if num_dead > 0:
                residual = (x - x_hat).detach()
                dead_pre_acts = pre_acts.masked_fill(~dead_mask.unsqueeze(0), float("-inf"))
                k_aux_eff = min(self.k_aux, num_dead)
                aux_vals, aux_idx = torch.topk(dead_pre_acts, k=k_aux_eff, dim=1)
                z_aux = torch.zeros_like(pre_acts).scatter_(1, aux_idx, aux_vals)
                e_hat = self.decoder(z_aux)
                self.last_aux_loss = F.mse_loss(e_hat, residual)
            else:
                self.last_aux_loss = torch.tensor(0.0, device=x.device)

        return x_hat

class CenteredUnitNormAE(nn.Module):
    """
    Low-dimensional autoencoder :
      - Pre-encoder centering via shared decoder bias (b_dec)
      - Unit-norm decoder columns (normalized after each optimizer step)
      - Tied weight initialization (encoder.weight = decoder.weight.T)
    """

    def __init__(self, input_dim: int = 256, latent_dim: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        self.b_dec = nn.Parameter(torch.zeros(input_dim))
        self.encoder = nn.Linear(input_dim, latent_dim, bias=True)
        self.decoder = nn.Linear(latent_dim, input_dim, bias=False)

        self.normalize_decoder()
        with torch.no_grad():
            self.encoder.weight.copy_(self.decoder.weight.T)
            self.encoder.bias.zero_()

    @torch.no_grad()
    def init_b_dec(self, train_loader) -> None:
        """Initialize decoder bias to the mean of normal training embeddings."""
        X_all = torch.cat([x for x, _ in train_loader], dim=0)
        self.b_dec.copy_(X_all.mean(dim=0).to(self.b_dec.device))

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Keep every decoder column at unit L2 norm."""
        self.decoder.weight.data = F.normalize(self.decoder.weight.data, p=2, dim=0)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x - self.b_dec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.decoder(z) + self.b_dec

from typing import List, Tuple
import torch
import torch.nn as nn


class KLSparseAutoencoder(nn.Module):
    """
    Overcomplete multi-layer Sparse Autoencoder using Andrew Ng's CS294A
    KL-divergence sparsity penalty on Sigmoid hidden activations.
    Default: 256 -> 512 -> 1024 -> 512 -> 256
    """

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dims: Tuple[int, ...] = (512, 1024),
        rho: float = 0.05,
        beta: float = 1e-2,
    ):
        super().__init__()
        if isinstance(hidden_dims, int):
            hidden_dims = (hidden_dims,)

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.rho = rho
        self.beta = beta
        self.last_sparsity_loss = None

        self.enc_layers = nn.ModuleList()
        in_d = input_dim
        for out_d in hidden_dims:
            self.enc_layers.append(nn.Sequential(nn.Linear(in_d, out_d), nn.Sigmoid()))
            in_d = out_d

        # Symmetric Decoder (final layer stays linear for real-valued embeddings)
        dec_layers: List[nn.Module] = []
        rev_dims = list(reversed(hidden_dims[:-1])) + [input_dim]
        for i, out_d in enumerate(rev_dims):
            dec_layers.append(nn.Linear(in_d, out_d))
            if i < len(rev_dims) - 1:
                dec_layers.append(nn.Sigmoid())
            in_d = out_d
        self.decoder = nn.Sequential(*dec_layers)

    def _kl_divergence(self, h: torch.Tensor) -> torch.Tensor:
        # Average activation per hidden unit across the batch (rho_hat)
        rho_hat = torch.clamp(h.mean(dim=0), 1e-6, 1.0 - 1e-6)
        rho = self.rho
        kl = rho * torch.log(rho / rho_hat) + (1.0 - rho) * torch.log((1.0 - rho) / (1.0 - rho_hat))
        return kl.mean()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.enc_layers:
            h = layer(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        kl_losses = []
        for layer in self.enc_layers:
            h = layer(h)
            if self.training:
                kl_losses.append(self._kl_divergence(h))

        if self.training:
            self.last_sparsity_loss = sum(kl_losses) / len(kl_losses)

        return self.decoder(h)
    
@torch.no_grad()
def compute_reconstruction_errors(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes per-sample MSE reconstruction error and returns (errors, labels)."""
    model.eval()
    all_errors, all_labels = [], []

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        x_hat = model(x_batch)
        mse = torch.mean((x_batch - x_hat) ** 2, dim=1)
        all_errors.append(mse.cpu().numpy())
        all_labels.append(y_batch.numpy())

    return np.concatenate(all_errors), np.concatenate(all_labels)


#Reconstruction error with mahalanobis

#Residual version
@torch.no_grad()
def fit_mahalanobis_stats_residual(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fits mean and Ledoit-Wolf regularized precision matrix on train data."""
    model.eval()
    residuals = []

    for x_batch, _ in train_loader:
        x_batch = x_batch.to(device)
        r = x_batch - model(x_batch)
        residuals.append(r.cpu().numpy())

    R = np.concatenate(residuals, axis=0)

    lw = LedoitWolf().fit(R)

    #this is the mean of the residuals
    mean_r = torch.tensor(lw.location_, dtype=torch.float32, device=device)

    #this is the covariance matrix of the residuals
    precision_r = torch.tensor(lw.precision_, dtype=torch.float32, device=device)
    return mean_r, precision_r

@torch.no_grad()
def compute_mahalanobis_residual_reconstruction_errors(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    mean_r: torch.Tensor,
    precision_r: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes squared Mahalanobis distance  and returns (errors, labels)."""
    model.eval()
    all_errors, all_labels = [], []

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        r = (x_batch - model(x_batch)) - mean_r
        # Squared Mahalanobis distance per sample: diag(r @ precision @ r.T)
        m_dist = torch.sum((r @ precision_r) * r, dim=1)
        all_errors.append(m_dist.cpu().numpy())
        all_labels.append(y_batch.numpy())

    return np.concatenate(all_errors), np.concatenate(all_labels)

#Raw version
@torch.no_grad()
def fit_raw_precision(train_loader: DataLoader, device: torch.device) -> torch.Tensor:
    """Fits Ledoit-Wolf precision matrix on raw normal X_train."""
    X = torch.cat([x for x, _ in train_loader], dim=0).cpu().numpy()
    lw = LedoitWolf().fit(X)
    return torch.tensor(lw.precision_, dtype=torch.float32, device=device)

@torch.no_grad()
def compute_mahalanobis_raw_reconstruction_errors(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    precision_x: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes (x - x_hat)^T @ Sigma_x^{-1} @ (x - x_hat) per sample."""
    model.eval()
    all_errors, all_labels = [], []

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        diff = x_batch - model(x_batch)
        dist = torch.sum((diff @ precision_x) * diff, dim=1)
        all_errors.append(dist.cpu().numpy())
        all_labels.append(y_batch.numpy())

    return np.concatenate(all_errors), np.concatenate(all_labels)

def train_autoencoder(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    early_stopping: bool = True,
    logger: Optional[TextLogger] = None,
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    """
    Trains the autoencoder using MSE loss and L2 regularization (weight_decay),
    with early stopping based on Validation Class 0 MSE.
    """
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val_bac = -1.0
    best_weights = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    history = {"train_mse": [], "val_mse_0": [], "val_mse_1": [], "val_roc_auc": [], "val_pr_auc": [], "weight_norm": [],
               "val_bac":[], "train_reg": []
               
               }
    #log part-------------------------------------------------
    def _log(msg: str):
        if logger:
            logger.log(msg)
        else:
            print(msg)
    _log(f"Training on {device} | epochs={epochs}, lr={lr}, weight_decay={weight_decay}")

    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if linear_layers:
        input_dim = linear_layers[0].in_features
        layer_dims = [input_dim] + [m.out_features for m in linear_layers]
        arch_str = " -> ".join(map(str, layer_dims))

        latent_info = ""
        if hasattr(model, "encoder"):
            enc_linears = [m for m in model.encoder.modules() if isinstance(m, nn.Linear)]
            if enc_linears:
                latent_info = f" | Bottleneck (latent) dim: {enc_linears[-1].out_features}"

        _log(f"Architecture | Input features: {input_dim}{latent_info} | Layers: {arch_str}")

    _log(f"{optimizer}")
    _log(f"Tracked param tensors: {len(optimizer.param_groups[0]['params'])}")
    _log(f"Active weight_decay: {optimizer.param_groups[0]['weight_decay']}")

    #training part-------------------------------------------------------------------------
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_reg = 0.0
        total_samples = 0
        for x_batch, _ in train_loader:
            x_batch = x_batch.to(device)
            optimizer.zero_grad()

            x_hat = model(x_batch)
            sq_error = (x_batch - x_hat) ** 2
            per_sample_mse = torch.mean(sq_error, dim=1)
            mse_loss = torch.mean(per_sample_mse)
            reg_loss = torch.tensor(0.0, device=device)

            if hasattr(model, "last_aux_loss") and model.last_aux_loss is not None:
                reg_loss = reg_loss + model.aux_alpha * model.last_aux_loss

            if hasattr(model, "last_sparsity_loss") and model.last_sparsity_loss is not None:
                reg_loss = reg_loss + model.beta * model.last_sparsity_loss

            loss = mse_loss + reg_loss

            loss.backward()
            optimizer.step()

            if hasattr(model, "normalize_decoder"):
                model.normalize_decoder()

            running_loss += mse_loss.item() * x_batch.size(0)
            running_reg += reg_loss.item() *x_batch.size(0)
            total_samples += x_batch.size(0)

        train_mse = running_loss / total_samples
        train_reg = running_reg / total_samples

        weight_norm = sum(p.detach().pow(2).sum().item() for p in model.parameters()) ** 0.5
        val_errors, val_labels = compute_reconstruction_errors(model, val_loader, device)
        val_mse_0 = float(np.mean(val_errors[val_labels == 0]))
        val_mse_1 = float(np.mean(val_errors[val_labels == 1]))
        val_auc = float(roc_auc_score(val_labels, val_errors))
        val_pr_auc = float(average_precision_score(val_labels, val_errors))
        fpr, tpr, _ = roc_curve(val_labels, val_errors)
        val_bac = float(np.max(0.5 * (tpr + (1.0 - fpr))))

        history["weight_norm"].append(weight_norm)
        history["train_mse"].append(train_mse)
        history["train_reg"].append(train_reg)
        history["val_mse_0"].append(val_mse_0)
        history["val_mse_1"].append(val_mse_1)
        history["val_roc_auc"].append(val_auc)
        history["val_pr_auc"].append(val_pr_auc)
        history["val_bac"].append(val_bac)

        _log(
            f"Epoch {epoch:03d} | Train MSE: {train_mse:.6f} | Train Reg: {train_reg:.6f} | "
            f"Val MSE (0): {val_mse_0:.6f} | Val MSE (1): {val_mse_1:.6f} | "
            f"Val ROC-AUC: {val_auc:.4f} | Val PR-AUC: {val_pr_auc:.4f} | Val BAC: {val_bac:.4f}"
        )

        if epoch == 1:
            first_param = next(model.parameters())
            _log(f"Adam state keys: {list(optimizer.state[first_param].keys())}")
            _log(f"Active weight_decay: {optimizer.param_groups[0]['weight_decay']}")

        if early_stopping:
            if epoch >= 5:
                if val_bac > best_val_bac:
                    best_val_bac = val_bac
                    best_weights = copy.deepcopy(model.state_dict())
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= patience:
                        _log(f"Early stopping triggered at epoch {epoch}.")
                        break

    model.load_state_dict(best_weights)
    return model, history


from typing import Dict, Optional
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_curve

def tune_threshold(
    val_errors: np.ndarray,
    val_labels: np.ndarray,
    num_steps: int = 1000,
    logger: Optional[TextLogger] = None,
    metric: str = "F1",
) -> Dict[str, float]:
    """
    Computes the baseline threshold (mean + 2*std on Class 0) and finds the
    optimal threshold on the mixed validation set for 'f1' or 'balanced_accuracy'.
    """
    errors_0 = val_errors[val_labels == 0]
    baseline_thresh = float(np.mean(errors_0) + 2.0 * np.std(errors_0))

    if metric == "F1":
        baseline_score = float(
            f1_score(val_labels, (val_errors > baseline_thresh).astype(int), zero_division=0)
        )
        candidates = np.linspace(val_errors.min(), val_errors.max(), num_steps)
        best_score, best_thresh = -1.0, baseline_thresh

        for t in candidates:
            score = f1_score(val_labels, (val_errors > t).astype(int), zero_division=0)
            if score > best_score:
                best_score = float(score)
                best_thresh = float(t)

    elif metric == "balanced_accuracy":
        baseline_score = float(
            balanced_accuracy_score(val_labels, (val_errors > baseline_thresh).astype(int))
        )
        fpr, tpr, thresholds = roc_curve(val_labels, val_errors)
        bac_scores = 0.5 * (tpr + (1.0 - fpr))
        best_idx = int(np.argmax(bac_scores))

        upper = thresholds[best_idx]
        lower_candidates = val_errors[val_errors < upper]
        if len(lower_candidates) > 0:
            best_thresh = float(0.5 * (upper + np.max(lower_candidates)))
        else:
            best_thresh = float(upper)

        best_score = float(
            balanced_accuracy_score(val_labels, (val_errors > best_thresh).astype(int))
        )

    else:
        raise ValueError(f"Unsupported metric '{metric}'. Choose 'f1' or 'balanced_accuracy'.")

    msg = (
        f"\n[Validation Threshold Tuning - {metric}]\n"
        f"  Baseline (mean + 2*std): {baseline_thresh:.6f} (Val {metric}: {baseline_score:.4f})\n"
        f"  Optimal Threshold:       {best_thresh:.6f} (Val {metric}: {best_score:.4f})"
    )
    if logger:
        logger.log(msg)
    else:
        print(msg)

    return {
        "baseline_threshold": baseline_thresh,
        "optimal_threshold": best_thresh,
        "val_baseline_metric": baseline_score,
        "val_optimal_metric": best_score,
    }

from typing import Dict, Optional
import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_curve

def evaluate_on_test(
    test_errors: np.ndarray,
    test_labels: np.ndarray,
    threshold: float,
    label_name: str = "Optimal",
    logger: Optional[TextLogger] = None,
) -> Dict[str, float]:
    """Evaluates reconstruction errors against a fixed threshold on the test set."""
    preds = (test_errors > threshold).astype(int)
    metrics = {
        "threshold": threshold,
        "precision": float(precision_score(test_labels, preds, zero_division=0)),
        "recall": float(recall_score(test_labels, preds, zero_division=0)),
        "f1": float(f1_score(test_labels, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(test_labels, test_errors)),
        "pr_auc": float(average_precision_score(test_labels, test_errors)),
        "balanced_accuracy": float(balanced_accuracy_score(test_labels, preds))
    }
    cm = confusion_matrix(test_labels, preds)

    msg = (
        f"\n[Test Results - {label_name} Threshold ({threshold:.6f})]\n"
        f"  Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f} | "
        f"F1: {metrics['f1']:.4f}\n"
        f"  ROC-AUC:   {metrics['roc_auc']:.4f} | PR-AUC: {metrics['pr_auc']:.4f}\n | BAC: {metrics['balanced_accuracy']:.4f}\n"
        f"  Confusion Matrix:\n{cm}"
    )
    if logger:
        logger.log(msg)
    else:
        print(msg)

    return metrics

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # controls Dropout on GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def run_timeseries_cv(
    df: pd.DataFrame,
    device: torch.device,
    n_folds: int = 3,
    eval_class0_count: int = 3000,
    hidden_dims: Tuple[int, ...] = (128, 64, 32, 4),
    dropout: float = 0.1,
    batch_size: int = 128,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    seed: int = 42,
    logger: Optional[TextLogger] = None,
) -> pd.DataFrame:
    """
    Runs an expanding-window TimeSeriesCV on the embeddings.

    Divides Class 1 into (n_folds + 1) chronological blocks and reserves the last
    (n_folds + 1) * eval_class0_count Class 0 samples as chronological eval blocks.
    In each fold k:
      - Train: all Class 0 samples strictly before Val block k
      - Val:   Class 0 block k + Class 1 block k
      - Test:  Class 0 block k+1 + Class 1 block k+1
    """
    def _log(msg: str):
        if logger:
            logger.log(msg)
        else:
            print(msg)

    feature_cols = [c for c in df.columns if c not in ("date", "label")]
    df_0 = df[df["label"] == 0].reset_index(drop=True)
    df_1 = df[df["label"] == 1].reset_index(drop=True)

    n_blocks = n_folds + 1
    total_eval_0 = n_blocks * eval_class0_count
    if len(df_0) <= total_eval_0:
        raise ValueError(
            f"Not enough Class 0 samples ({len(df_0)}) for {n_folds} folds "
            f"with eval_class0_count={eval_class0_count}."
        )

    # Reserve chronological eval blocks at the end of Class 0, and split Class 1 equally
    base_train_0_end = len(df_0) - total_eval_0
    blocks_1 = np.array_split(df_1, n_blocks)

    fold_results: List[Dict[str, float]] = []

    for fold in range(n_folds):
        _log(f"\n{'=' * 60}\nTimeSeriesCV Fold {fold + 1}/{n_folds}\n{'=' * 60}")
        torch.manual_seed(seed + fold)
        np.random.seed(seed + fold)

        # 1. Slice expanding Train (Class 0) and consecutive Val / Test blocks
        val_0_start = base_train_0_end + fold * eval_class0_count
        test_0_start = val_0_start + eval_class0_count
        test_0_end = test_0_start + eval_class0_count

        train_0 = df_0.iloc[:val_0_start]
        val_0 = df_0.iloc[val_0_start:test_0_start]
        test_0 = df_0.iloc[test_0_start:test_0_end]

        val_1 = blocks_1[fold]
        test_1 = blocks_1[fold + 1]

        val_df = pd.concat([val_0, val_1], ignore_index=True)
        test_df = pd.concat([test_0, test_1], ignore_index=True)

        # 2. Build DataLoaders
        train_ds = TensorDataset(
            torch.tensor(train_0[feature_cols].values, dtype=torch.float32),
            torch.tensor(train_0["label"].values, dtype=torch.long),
        )
        val_ds = TensorDataset(
            torch.tensor(val_df[feature_cols].values, dtype=torch.float32),
            torch.tensor(val_df["label"].values, dtype=torch.long),
        )
        test_ds = TensorDataset(
            torch.tensor(test_df[feature_cols].values, dtype=torch.float32),
            torch.tensor(test_df["label"].values, dtype=torch.long),
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=(len(train_ds) % batch_size == 1),
        )
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

        _log(
            f"Samples -> Train(0): {len(train_0)} | "
            f"Val(0/1): {len(val_0)}/{len(val_1)} | "
            f"Test(0/1): {len(test_0)}/{len(test_1)}"
        )

        # 3. Train, tune threshold on Val, evaluate on Test
        model = DenseAutoencoder(
            input_dim=len(feature_cols),
            hidden_dims=hidden_dims,
            dropout=dropout,
        )
        model, _ = train_autoencoder(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            logger=logger,
        )

        val_errors, val_labels = compute_reconstruction_errors(model, val_loader, device)
        thresh = tune_threshold(val_errors, val_labels, logger=logger)

        test_errors, test_labels = compute_reconstruction_errors(model, test_loader, device)
        metrics = evaluate_on_test(
            test_errors=test_errors,
            test_labels=test_labels,
            threshold=thresh["optimal_threshold"],
            label_name=f"Fold {fold + 1} Optimal",
            logger=logger,
        )
        metrics["fold"] = fold + 1
        fold_results.append(metrics)

    # 4. Aggregate Mean ± Std across folds
    results_df = pd.DataFrame(fold_results).set_index("fold")
    _log(f"\n{'=' * 60}\nTimeSeriesCV Summary ({n_folds} Folds)\n{'=' * 60}")
    for col in ["precision", "recall", "f1", "roc_auc", "pr_auc"]:
        mean_v = results_df[col].mean()
        std_v = results_df[col].std()
        _log(f"  {col.upper():<10}: {mean_v:.4f} ± {std_v:.4f}")

    return results_df