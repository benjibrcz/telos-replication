from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from telosrep.config import ensure_dirs, load_yaml, resolve_paths
from telosrep.data.datasets import GridProbeDataset


class LinearGridProbe(nn.Module):
    def __init__(self, d_in: int, v: int, n_classes: int):
        super().__init__()
        self.v = v
        self.n_classes = n_classes
        self.fc = nn.Linear(d_in, v * v * n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        logits = self.fc(x).view(b, self.v, self.v, self.n_classes)
        return logits


class MLPGridProbe(nn.Module):
    def __init__(self, d_in: int, v: int, n_classes: int, hidden_dim: int = 256):
        super().__init__()
        self.v = v
        self.n_classes = n_classes
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, v * v * n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        logits = self.net(x).view(b, self.v, self.v, self.n_classes)
        return logits


@torch.no_grad()
def eval_probe(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    correct = 0
    total = 0
    for batch in loader:
        x = batch.x.to(device)
        y = batch.y.to(device)
        logits = model(x)  # [B,V,V,C]
        pred = logits.argmax(dim=-1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return {"cell_acc": float(correct / max(1, total))}


def train_probe(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, *, epochs: int, lr: float, device: str):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val = -1.0
    best_state = None
    for _epoch in range(epochs):
        model.train()
        for batch in tqdm(train_loader, desc="train", leave=False):
            x = batch.x.to(device)
            y = batch.y.to(device)  # [B,V,V]
            logits = model(x)  # [B,V,V,C]
            b, v1, v2, c = logits.shape
            loss = loss_fn(logits.view(b * v1 * v2, c), y.view(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        metrics = eval_probe(model, val_loader, device=device)
        if metrics["cell_acc"] > best_val:
            best_val = metrics["cell_acc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def _infer_n_classes(dataset: GridProbeDataset) -> int:
    y = dataset.y
    return int(torch.max(y).item()) + 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--layer", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    paths = resolve_paths(cfg["outputs_dir"])
    ensure_dirs(paths)

    ds_dir = paths.probes_dir / "datasets"
    meta_path = ds_dir / "grid_dataset_meta.json"
    if not meta_path.exists():
        raise RuntimeError(f"Missing dataset meta at {meta_path}. Run scripts/02_build_datasets.py first.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    layer = args.layer or meta["layer"]

    train_npz = ds_dir / f"grid_{layer}_train.npz"
    val_npz = ds_dir / f"grid_{layer}_val.npz"
    test_npz = ds_dir / f"grid_{layer}_test.npz"

    train_ds = GridProbeDataset(train_npz)
    val_ds = GridProbeDataset(val_npz)
    test_ds = GridProbeDataset(test_npz)

    d_in = int(train_ds.x.shape[1])
    v = int(train_ds.y.shape[1])
    n_classes = _infer_n_classes(train_ds)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    bs = int(cfg["probes"]["grid"].get("batch_size", 256))
    epochs = int(cfg["probes"]["grid"].get("epochs", 5))
    lr = float(cfg["probes"]["grid"].get("lr", 1e-3))
    hidden_dim = int(cfg["probes"]["grid"].get("hidden_dim", 256))

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False)

    out_dir = paths.probes_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {"layer": layer, "d_in": d_in, "v": v, "n_classes": n_classes}

    # Linear
    lin = LinearGridProbe(d_in=d_in, v=v, n_classes=n_classes)
    lin = train_probe(lin, train_loader, val_loader, epochs=epochs, lr=lr, device=device)
    lin_test = eval_probe(lin, test_loader, device=device)
    results["linear"] = lin_test
    torch.save(lin.state_dict(), out_dir / f"grid_linear_{layer}.pt")

    # MLP
    mlp = MLPGridProbe(d_in=d_in, v=v, n_classes=n_classes, hidden_dim=hidden_dim)
    mlp = train_probe(mlp, train_loader, val_loader, epochs=epochs, lr=lr, device=device)
    mlp_test = eval_probe(mlp, test_loader, device=device)
    results["mlp"] = mlp_test
    torch.save(mlp.state_dict(), out_dir / f"grid_mlp_{layer}.pt")

    metrics_path = out_dir / f"grid_probe_metrics_{layer}.json"
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()


