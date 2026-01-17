"""
Cognitive map probes for cell identity prediction.

Probes predict cell type (agent, goal, wall, empty) from:
- Residual stream activations at the last prompt token
- Cell coordinates (x, y)

Probe types:
- Linear probe: Logistic regression with L2 regularization
- MLP probe: One hidden layer (1024 units) with ReLU

Hyperparameters from Telos paper:
- Linear: reg=0.01, lr=1e-3, Adam, 100 epochs
- MLP: hidden_dim=1024, lr=3e-4, reg=1e-3, Adam, 300 epochs
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# Cell type labels
CELL_LABELS = {
    "empty": 0,
    "wall": 1,
    "agent": 2,
    "goal": 3,
}
LABEL_NAMES = {v: k for k, v in CELL_LABELS.items()}
N_CLASSES = 4


class CogMapDataset(Dataset):
    """Dataset for cognitive map probe training.

    Each example is:
    - Input: [activation, x_coord, y_coord] (normalized)
    - Target: cell_type (0=empty, 1=wall, 2=agent, 3=goal)
    """

    def __init__(
        self,
        activations: np.ndarray,  # [N, hidden_dim]
        coords: np.ndarray,  # [N, 2] - (y, x) coordinates
        labels: np.ndarray,  # [N] - cell type labels
        normalize: bool = True,
        act_mean: np.ndarray | None = None,
        act_std: np.ndarray | None = None,
        grid_size: int = 15,  # For normalizing coordinates
    ):
        """Initialize the dataset.

        Args:
            activations: Activation vectors [N, hidden_dim]
            coords: Cell coordinates [N, 2] as (y, x)
            labels: Cell type labels [N]
            normalize: Whether to normalize activations
            act_mean, act_std: Pre-computed normalization stats (for val/test)
            grid_size: Maximum grid size for coordinate normalization
        """
        self.n_samples = len(activations)
        self.hidden_dim = activations.shape[1]
        self.grid_size = grid_size

        # Store raw data
        self.activations = activations.astype(np.float32)
        self.coords = coords.astype(np.float32)
        self.labels = labels.astype(np.int64)

        # Normalize activations
        if normalize:
            if act_mean is None:
                self.act_mean = self.activations.mean(axis=0)
                self.act_std = self.activations.std(axis=0) + 1e-8
            else:
                self.act_mean = act_mean
                self.act_std = act_std

            self.activations = (self.activations - self.act_mean) / self.act_std
        else:
            self.act_mean = np.zeros(self.hidden_dim)
            self.act_std = np.ones(self.hidden_dim)

        # Normalize coordinates to [0, 1]
        self.coords = self.coords / grid_size

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        # Concatenate activation with coordinates
        act = torch.from_numpy(self.activations[idx])
        coord = torch.from_numpy(self.coords[idx])
        x = torch.cat([act, coord], dim=0)

        y = self.labels[idx]
        return x, y

    @property
    def input_dim(self) -> int:
        """Dimension of input features (activation + 2 coords)."""
        return self.hidden_dim + 2

    def get_normalization_stats(self) -> tuple[np.ndarray, np.ndarray]:
        """Get activation mean and std for use in other datasets."""
        return self.act_mean, self.act_std


class LinearProbe(nn.Module):
    """Linear probe for cell type prediction."""

    def __init__(self, input_dim: int, n_classes: int = N_CLASSES):
        super().__init__()
        self.linear = nn.Linear(input_dim, n_classes)

    def forward(self, x):
        return self.linear(x)


class MLPProbe(nn.Module):
    """MLP probe with one hidden layer for cell type prediction.

    Architecture from Telos:
    - Input: [activation, x, y]
    - Hidden: 1024 units with ReLU
    - Output: 4 classes
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 1024,
        n_classes: int = N_CLASSES,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


@dataclass
class ProbeConfig:
    """Configuration for probe training."""

    # Model
    probe_type: str = "linear"  # "linear" or "mlp"
    hidden_dim: int = 1024  # For MLP

    # Training
    lr: float = 1e-3  # Linear: 1e-3, MLP: 3e-4
    weight_decay: float = 0.01  # L2 regularization
    epochs: int = 100  # Linear: 100, MLP: 300
    batch_size: int = 256
    dropout: float = 0.0

    # Early stopping
    patience: int = 10
    min_delta: float = 1e-4

    @classmethod
    def linear_default(cls) -> "ProbeConfig":
        """Default config for linear probe (from Telos paper)."""
        return cls(
            probe_type="linear",
            lr=1e-3,
            weight_decay=0.01,
            epochs=100,
        )

    @classmethod
    def mlp_default(cls) -> "ProbeConfig":
        """Default config for MLP probe (from Telos paper)."""
        return cls(
            probe_type="mlp",
            hidden_dim=1024,
            lr=3e-4,
            weight_decay=1e-3,
            epochs=300,
        )


@dataclass
class ProbeMetrics:
    """Metrics for probe evaluation."""

    accuracy: float
    per_class_accuracy: dict[str, float]
    per_class_precision: dict[str, float]
    per_class_recall: dict[str, float]
    per_class_f1: dict[str, float]
    confusion_matrix: np.ndarray

    # For agent/goal localization
    agent_localization_accuracy: float | None = None
    goal_localization_accuracy: float | None = None
    agent_mean_distance_error: float | None = None
    goal_mean_distance_error: float | None = None

    def to_dict(self) -> dict:
        return {
            "accuracy": self.accuracy,
            "per_class_accuracy": self.per_class_accuracy,
            "per_class_precision": self.per_class_precision,
            "per_class_recall": self.per_class_recall,
            "per_class_f1": self.per_class_f1,
            "confusion_matrix": self.confusion_matrix.tolist(),
            "agent_localization_accuracy": self.agent_localization_accuracy,
            "goal_localization_accuracy": self.goal_localization_accuracy,
            "agent_mean_distance_error": self.agent_mean_distance_error,
            "goal_mean_distance_error": self.goal_mean_distance_error,
        }


def train_probe(
    train_dataset: CogMapDataset,
    val_dataset: CogMapDataset | None = None,
    config: ProbeConfig | None = None,
    device: str = "cpu",
    verbose: bool = True,
) -> tuple[nn.Module, dict]:
    """Train a probe on the dataset.

    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset (optional)
        config: Probe configuration
        device: Device to train on
        verbose: Whether to print progress

    Returns:
        Tuple of (trained model, training history)
    """
    if config is None:
        config = ProbeConfig.linear_default()

    # Create model
    input_dim = train_dataset.input_dim
    if config.probe_type == "linear":
        model = LinearProbe(input_dim)
    else:
        model = MLPProbe(input_dim, hidden_dim=config.hidden_dim, dropout=config.dropout)

    model = model.to(device)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=0,
        )

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    # Training loop
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_acc = 0.0
    best_model_state = None
    patience_counter = 0

    for epoch in range(config.epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (logits.argmax(dim=1) == y).sum().item()
            train_total += len(y)

        train_loss /= train_total
        train_acc = train_correct / train_total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)

        # Validation
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for x, y in val_loader:
                    x = x.to(device)
                    y = y.to(device)

                    logits = model(x)
                    loss = F.cross_entropy(logits, y)

                    val_loss += loss.item() * len(y)
                    val_correct += (logits.argmax(dim=1) == y).sum().item()
                    val_total += len(y)

            val_loss /= val_total
            val_acc = val_correct / val_total

            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            # Early stopping
            if val_acc > best_val_acc + config.min_delta:
                best_val_acc = val_acc
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= config.patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch + 1}")
                break

            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{config.epochs}: "
                      f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
                      f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")
        else:
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{config.epochs}: "
                      f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}")

    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model, history


def evaluate_probe(
    model: nn.Module,
    dataset: CogMapDataset,
    device: str = "cpu",
    grid_size: int | None = None,
) -> ProbeMetrics:
    """Evaluate a probe on a dataset.

    Args:
        model: Trained probe model
        dataset: Evaluation dataset
        device: Device to evaluate on
        grid_size: Grid size for localization accuracy

    Returns:
        ProbeMetrics with detailed evaluation results
    """
    model = model.to(device)
    model.eval()

    loader = DataLoader(dataset, batch_size=256, shuffle=False)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Overall accuracy
    accuracy = (all_preds == all_labels).mean()

    # Per-class metrics
    per_class_accuracy = {}
    per_class_precision = {}
    per_class_recall = {}
    per_class_f1 = {}

    for label_idx, label_name in LABEL_NAMES.items():
        # True positives, false positives, false negatives
        tp = ((all_preds == label_idx) & (all_labels == label_idx)).sum()
        fp = ((all_preds == label_idx) & (all_labels != label_idx)).sum()
        fn = ((all_preds != label_idx) & (all_labels == label_idx)).sum()

        # Per-class accuracy
        mask = all_labels == label_idx
        if mask.sum() > 0:
            per_class_accuracy[label_name] = (all_preds[mask] == all_labels[mask]).mean()
        else:
            per_class_accuracy[label_name] = 0.0

        # Precision
        if tp + fp > 0:
            per_class_precision[label_name] = tp / (tp + fp)
        else:
            per_class_precision[label_name] = 0.0

        # Recall
        if tp + fn > 0:
            per_class_recall[label_name] = tp / (tp + fn)
        else:
            per_class_recall[label_name] = 0.0

        # F1
        p = per_class_precision[label_name]
        r = per_class_recall[label_name]
        if p + r > 0:
            per_class_f1[label_name] = 2 * p * r / (p + r)
        else:
            per_class_f1[label_name] = 0.0

    # Confusion matrix
    confusion_matrix = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int32)
    for pred, label in zip(all_preds, all_labels):
        confusion_matrix[label, pred] += 1

    return ProbeMetrics(
        accuracy=float(accuracy),
        per_class_accuracy=per_class_accuracy,
        per_class_precision=per_class_precision,
        per_class_recall=per_class_recall,
        per_class_f1=per_class_f1,
        confusion_matrix=confusion_matrix,
    )


def build_probe_dataset_from_grids(
    grids: list["Grid"],
    activations_per_grid: list[np.ndarray],
    split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> tuple[CogMapDataset, CogMapDataset, CogMapDataset]:
    """Build train/val/test datasets from grids and their activations.

    Args:
        grids: List of Grid instances
        activations_per_grid: List of activation vectors [hidden_dim], one per grid
        split_ratios: (train, val, test) split ratios
        seed: Random seed for splitting

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    rng = np.random.RandomState(seed)

    all_activations = []
    all_coords = []
    all_labels = []

    for grid, act in zip(grids, activations_per_grid):
        grid_labels = grid.get_numpy_grid()
        size = grid.size

        for y in range(size):
            for x in range(size):
                label = grid_labels[y, x]
                # Map grid labels to probe labels
                # Grid: 0=empty, 1=wall, 2=agent, 3=goal
                # Probe: same
                all_activations.append(act)
                all_coords.append([y, x])
                all_labels.append(label)

    all_activations = np.array(all_activations)
    all_coords = np.array(all_coords)
    all_labels = np.array(all_labels)

    # Shuffle
    n = len(all_activations)
    indices = rng.permutation(n)

    # Split
    n_train = int(n * split_ratios[0])
    n_val = int(n * split_ratios[1])

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    # Create datasets
    train_dataset = CogMapDataset(
        all_activations[train_idx],
        all_coords[train_idx],
        all_labels[train_idx],
        normalize=True,
    )

    act_mean, act_std = train_dataset.get_normalization_stats()

    val_dataset = CogMapDataset(
        all_activations[val_idx],
        all_coords[val_idx],
        all_labels[val_idx],
        normalize=True,
        act_mean=act_mean,
        act_std=act_std,
    )

    test_dataset = CogMapDataset(
        all_activations[test_idx],
        all_coords[test_idx],
        all_labels[test_idx],
        normalize=True,
        act_mean=act_mean,
        act_std=act_std,
    )

    return train_dataset, val_dataset, test_dataset


if __name__ == "__main__":
    print("Testing cognitive map probes...")

    # Create synthetic data for testing
    np.random.seed(42)
    n_samples = 1000
    hidden_dim = 64

    # Synthetic activations
    activations = np.random.randn(n_samples, hidden_dim).astype(np.float32)

    # Synthetic coordinates
    coords = np.random.randint(0, 10, size=(n_samples, 2)).astype(np.float32)

    # Synthetic labels (somewhat correlated with coordinates for testability)
    labels = np.zeros(n_samples, dtype=np.int64)
    for i in range(n_samples):
        y, x = coords[i]
        if y == 0 or y == 9 or x == 0 or x == 9:
            labels[i] = CELL_LABELS["wall"]
        elif y == 5 and x == 5:
            labels[i] = CELL_LABELS["agent"]
        elif y == 2 and x == 7:
            labels[i] = CELL_LABELS["goal"]
        else:
            labels[i] = CELL_LABELS["empty"]

    # Split
    n_train = 800
    n_val = 100

    train_dataset = CogMapDataset(
        activations[:n_train],
        coords[:n_train],
        labels[:n_train],
    )

    val_dataset = CogMapDataset(
        activations[n_train:n_train + n_val],
        coords[n_train:n_train + n_val],
        labels[n_train:n_train + n_val],
        act_mean=train_dataset.act_mean,
        act_std=train_dataset.act_std,
    )

    test_dataset = CogMapDataset(
        activations[n_train + n_val:],
        coords[n_train + n_val:],
        labels[n_train + n_val:],
        act_mean=train_dataset.act_mean,
        act_std=train_dataset.act_std,
    )

    print(f"Dataset sizes: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")
    print(f"Input dimension: {train_dataset.input_dim}")

    # Train linear probe
    print("\nTraining linear probe...")
    config = ProbeConfig.linear_default()
    config.epochs = 50  # Fewer for testing
    linear_model, linear_history = train_probe(
        train_dataset, val_dataset, config, verbose=True
    )

    # Evaluate
    print("\nEvaluating linear probe on test set...")
    metrics = evaluate_probe(linear_model, test_dataset)
    print(f"Accuracy: {metrics.accuracy:.4f}")
    print(f"Per-class accuracy: {metrics.per_class_accuracy}")
    print(f"Per-class F1: {metrics.per_class_f1}")

    # Train MLP probe
    print("\n" + "=" * 50)
    print("Training MLP probe...")
    config = ProbeConfig.mlp_default()
    config.epochs = 50
    config.hidden_dim = 128  # Smaller for testing
    mlp_model, mlp_history = train_probe(
        train_dataset, val_dataset, config, verbose=True
    )

    # Evaluate
    print("\nEvaluating MLP probe on test set...")
    metrics = evaluate_probe(mlp_model, test_dataset)
    print(f"Accuracy: {metrics.accuracy:.4f}")
    print(f"Per-class accuracy: {metrics.per_class_accuracy}")
