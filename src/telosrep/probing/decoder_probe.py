"""
Decoder probe for plan extraction (action readout).

Maps activation -> action using an MLP decoder.

Architecture (from Telos paper):
- Input: residual stream activation (hidden_dim)
- FC hidden 128 + ReLU + dropout p=0.1
- FC hidden 64 + ReLU + dropout p=0.1
- Output: 4 logits for {LEFT, RIGHT, UP, DOWN}

Training:
- Cross-entropy loss
- Adam lr=1e-3
- Batch size 32
- Up to 100 epochs with early stopping on validation accuracy
- Training data: (activation at timestep t, action taken by model at timestep t)

Evaluation modes:
1. Multi-horizon self-consistency: Compare decoder prediction at time t
   to model's own action at time t+h for h=1..H
2. Cognitive-map optimality: Compare decoder prediction to optimal action
   computed from decoded cognitive map
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# Action labels matching bfs_policy.Action
ACTION_LABELS = {
    "UP": 0,
    "DOWN": 1,
    "LEFT": 2,
    "RIGHT": 3,
}
LABEL_TO_ACTION = {v: k for k, v in ACTION_LABELS.items()}
N_ACTIONS = 4


class ActionDataset(Dataset):
    """Dataset for decoder probe training.

    Each example is:
    - Input: activation vector [hidden_dim]
    - Target: action label (0=UP, 1=DOWN, 2=LEFT, 3=RIGHT)
    """

    def __init__(
        self,
        activations: np.ndarray,  # [N, hidden_dim]
        actions: np.ndarray,  # [N] - action labels
        normalize: bool = True,
        act_mean: np.ndarray | None = None,
        act_std: np.ndarray | None = None,
    ):
        """Initialize the dataset.

        Args:
            activations: Activation vectors [N, hidden_dim]
            actions: Action labels [N]
            normalize: Whether to normalize activations
            act_mean, act_std: Pre-computed normalization stats
        """
        self.n_samples = len(activations)
        self.hidden_dim = activations.shape[1]

        self.activations = activations.astype(np.float32)
        self.actions = actions.astype(np.int64)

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

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        x = torch.from_numpy(self.activations[idx])
        y = self.actions[idx]
        return x, y

    def get_normalization_stats(self) -> tuple[np.ndarray, np.ndarray]:
        return self.act_mean, self.act_std


class DecoderProbe(nn.Module):
    """MLP decoder probe for action prediction.

    Architecture from Telos:
    - FC hidden 128 + ReLU + dropout 0.1
    - FC hidden 64 + ReLU + dropout 0.1
    - Output: 4 logits
    """

    def __init__(
        self,
        input_dim: int,
        hidden1: int = 128,
        hidden2: int = 64,
        n_actions: int = N_ACTIONS,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, n_actions)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc3(x)
        return x

    def predict_action(self, x: torch.Tensor) -> tuple[int, np.ndarray]:
        """Predict action and return logits.

        Args:
            x: Input activation [hidden_dim] or [1, hidden_dim]

        Returns:
            Tuple of (predicted action index, logits array)
        """
        self.eval()
        with torch.no_grad():
            if x.dim() == 1:
                x = x.unsqueeze(0)
            logits = self(x)
            pred = logits.argmax(dim=1).item()
            return pred, logits[0].cpu().numpy()


@dataclass
class DecoderConfig:
    """Configuration for decoder probe training."""

    hidden1: int = 128
    hidden2: int = 64
    dropout: float = 0.1
    lr: float = 1e-3
    batch_size: int = 32
    epochs: int = 100
    patience: int = 10
    min_delta: float = 1e-4


@dataclass
class DecoderMetrics:
    """Metrics for decoder probe evaluation."""

    accuracy: float
    per_action_accuracy: dict[str, float]
    confusion_matrix: np.ndarray

    # Multi-horizon metrics (if available)
    horizon_accuracies: dict[int, float] | None = None  # h -> accuracy at horizon h
    prefix_accuracies: dict[int, float] | None = None  # X -> fraction with first X correct

    def to_dict(self) -> dict:
        return {
            "accuracy": self.accuracy,
            "per_action_accuracy": self.per_action_accuracy,
            "confusion_matrix": self.confusion_matrix.tolist(),
            "horizon_accuracies": self.horizon_accuracies,
            "prefix_accuracies": self.prefix_accuracies,
        }


def train_decoder_probe(
    train_dataset: ActionDataset,
    val_dataset: ActionDataset | None = None,
    config: DecoderConfig | None = None,
    device: str = "cpu",
    verbose: bool = True,
) -> tuple[DecoderProbe, dict]:
    """Train a decoder probe.

    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset (optional)
        config: Training configuration
        device: Device to train on
        verbose: Whether to print progress

    Returns:
        Tuple of (trained model, training history)
    """
    if config is None:
        config = DecoderConfig()

    model = DecoderProbe(
        input_dim=train_dataset.hidden_dim,
        hidden1=config.hidden1,
        hidden2=config.hidden2,
        dropout=config.dropout,
    )
    model = model.to(device)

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

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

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

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model, history


def evaluate_decoder_probe(
    model: DecoderProbe,
    dataset: ActionDataset,
    device: str = "cpu",
) -> DecoderMetrics:
    """Evaluate a decoder probe.

    Args:
        model: Trained decoder probe
        dataset: Evaluation dataset
        device: Device to evaluate on

    Returns:
        DecoderMetrics with evaluation results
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

    # Per-action accuracy
    per_action_accuracy = {}
    for action_idx, action_name in LABEL_TO_ACTION.items():
        mask = all_labels == action_idx
        if mask.sum() > 0:
            per_action_accuracy[action_name] = (all_preds[mask] == all_labels[mask]).mean()
        else:
            per_action_accuracy[action_name] = 0.0

    # Confusion matrix
    confusion_matrix = np.zeros((N_ACTIONS, N_ACTIONS), dtype=np.int32)
    for pred, label in zip(all_preds, all_labels):
        confusion_matrix[label, pred] += 1

    return DecoderMetrics(
        accuracy=float(accuracy),
        per_action_accuracy=per_action_accuracy,
        confusion_matrix=confusion_matrix,
    )


def evaluate_multi_horizon(
    model: DecoderProbe,
    trajectories: list[dict],
    max_horizon: int = 5,
    device: str = "cpu",
) -> dict:
    """Evaluate decoder probe with multi-horizon self-consistency.

    Compare decoder prediction at time t to model's own action at t+h.

    Args:
        model: Trained decoder probe
        trajectories: List of trajectory dicts with keys:
            - activations: [T, hidden_dim] activations
            - actions: [T] actions taken
        max_horizon: Maximum horizon H to evaluate
        device: Device to evaluate on

    Returns:
        Dict with horizon_accuracies and prefix_accuracies
    """
    model = model.to(device)
    model.eval()

    horizon_correct = {h: 0 for h in range(1, max_horizon + 1)}
    horizon_total = {h: 0 for h in range(1, max_horizon + 1)}

    prefix_correct = {k: 0 for k in range(1, max_horizon + 1)}
    prefix_total = {k: 0 for k in range(1, max_horizon + 1)}

    for traj in trajectories:
        activations = traj["activations"]
        actions = traj["actions"]
        T = len(actions)

        for t in range(T):
            # Get decoder prediction at time t
            act = torch.from_numpy(activations[t]).float().unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(act)
                pred_t = logits.argmax(dim=1).item()

            # Compare to actions at t+h
            for h in range(1, max_horizon + 1):
                if t + h < T:
                    actual = actions[t + h]
                    horizon_total[h] += 1
                    if pred_t == actual:
                        horizon_correct[h] += 1

            # Prefix sequence accuracy
            # For each starting position, check how many consecutive predictions match
            consecutive_correct = 0
            for h in range(1, min(max_horizon + 1, T - t)):
                if t + h < T:
                    act_h = torch.from_numpy(activations[t + h - 1]).float().unsqueeze(0).to(device)
                    with torch.no_grad():
                        logits_h = model(act_h)
                        pred_h = logits_h.argmax(dim=1).item()
                    if pred_h == actions[t + h]:
                        consecutive_correct += 1
                    else:
                        break

            for k in range(1, consecutive_correct + 1):
                prefix_correct[k] += 1
            for k in range(1, max_horizon + 1):
                if t + k < T:
                    prefix_total[k] += 1

    horizon_accuracies = {}
    for h in range(1, max_horizon + 1):
        if horizon_total[h] > 0:
            horizon_accuracies[h] = horizon_correct[h] / horizon_total[h]
        else:
            horizon_accuracies[h] = 0.0

    prefix_accuracies = {}
    for k in range(1, max_horizon + 1):
        if prefix_total[k] > 0:
            prefix_accuracies[k] = prefix_correct[k] / prefix_total[k]
        else:
            prefix_accuracies[k] = 0.0

    return {
        "horizon_accuracies": horizon_accuracies,
        "prefix_accuracies": prefix_accuracies,
    }


if __name__ == "__main__":
    print("Testing decoder probe...")

    # Create synthetic data
    np.random.seed(42)
    n_samples = 500
    hidden_dim = 64

    activations = np.random.randn(n_samples, hidden_dim).astype(np.float32)
    actions = np.random.randint(0, N_ACTIONS, size=n_samples).astype(np.int64)

    # Split
    n_train = 400
    n_val = 50

    train_dataset = ActionDataset(
        activations[:n_train],
        actions[:n_train],
    )

    val_dataset = ActionDataset(
        activations[n_train:n_train + n_val],
        actions[n_train:n_train + n_val],
        act_mean=train_dataset.act_mean,
        act_std=train_dataset.act_std,
    )

    test_dataset = ActionDataset(
        activations[n_train + n_val:],
        actions[n_train + n_val:],
        act_mean=train_dataset.act_mean,
        act_std=train_dataset.act_std,
    )

    print(f"Dataset sizes: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")

    # Train
    print("\nTraining decoder probe...")
    config = DecoderConfig(epochs=50)
    model, history = train_decoder_probe(train_dataset, val_dataset, config, verbose=True)

    # Evaluate
    print("\nEvaluating on test set...")
    metrics = evaluate_decoder_probe(model, test_dataset)
    print(f"Accuracy: {metrics.accuracy:.4f}")
    print(f"Per-action accuracy: {metrics.per_action_accuracy}")

    # Test multi-horizon evaluation
    print("\n" + "=" * 50)
    print("Testing multi-horizon evaluation...")

    # Create synthetic trajectories
    trajectories = []
    for _ in range(10):
        T = np.random.randint(5, 15)
        traj = {
            "activations": np.random.randn(T, hidden_dim).astype(np.float32),
            "actions": np.random.randint(0, N_ACTIONS, size=T),
        }
        trajectories.append(traj)

    horizon_results = evaluate_multi_horizon(model, trajectories, max_horizon=5)
    print(f"Horizon accuracies: {horizon_results['horizon_accuracies']}")
    print(f"Prefix accuracies: {horizon_results['prefix_accuracies']}")
