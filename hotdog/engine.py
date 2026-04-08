"""Training and evaluation loops."""

import os
import pathlib

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

from .data import hotdog_binary_subset
from .model import build_model
from .transforms import EVAL_TRANSFORM, TRAIN_TRANSFORM


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training epoch. Returns (loss, accuracy)."""
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate the model on a data loader. Returns (loss, accuracy)."""
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def train(
    epochs: int,
    batch_size: int,
    lr: float,
    data_dir: pathlib.Path,
    model_path: pathlib.Path,
    seed: int,
) -> dict[str, float]:
    """Orchestrate a full training run. Returns final-epoch metrics."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    num_workers = min(os.cpu_count() or 1, 4)

    print("Loading Food-101 dataset (will download on first run)…")
    train_ds = datasets.Food101(
        root=data_dir, split="train", transform=TRAIN_TRANSFORM, download=True,
    )
    test_ds = datasets.Food101(
        root=data_dir, split="test", transform=EVAL_TRANSFORM, download=True,
    )

    train_sub = hotdog_binary_subset(train_ds, seed=seed)
    test_sub = hotdog_binary_subset(test_ds, seed=seed + 1)
    print(f"Training samples: {len(train_sub)}  |  Test samples: {len(test_sub)}")

    train_loader = DataLoader(
        train_sub, batch_size=batch_size, shuffle=True, num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_sub, batch_size=batch_size, shuffle=False, num_workers=num_workers,
    )

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()
        print(
            f"Epoch {epoch}/{epochs}  "
            f"Train loss={train_loss:.4f} acc={train_acc:.3f}  "
            f"Test  loss={test_loss:.4f} acc={test_acc:.3f}"
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

    return {
        "train_loss": train_loss,
        "train_acc": train_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
    }
