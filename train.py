import torch
import torch.nn as nn
import time


def train(model, dataloader, optimizer, criterion, device):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        logits = model(x)
        loss = criterion(logits, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total

def get_class_weights(dataset, num_classes, device):
    labels = torch.tensor(
        [int(dataset[i][1]) for i in range(len(dataset))],
        dtype=torch.long,
    )

    counts = torch.bincount(labels, minlength=num_classes)

    weights = len(labels) / (num_classes * counts.clamp(min=1))

    return weights.to(device=device, dtype=torch.float32)


def fit(
    model,
    train_loader,
    val_loader=None,
    epochs=10,
    lr=1e-3,
    device=None,
):
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model = model.to(device)
    num_classes = model.num_classes

    criterion = nn.CrossEntropyLoss(weight=get_class_weights(train_loader.dataset, num_classes, device))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4,
    )

    history = {
        "train_loss": [],
        "train_acc": [],
        "epoch_time": [],
    }

    if val_loader is not None:
        history["val_loss"] = []
        history["val_acc"] = []

    start_time = time.perf_counter()

    for epoch in range(epochs):
        epoch_start = time.perf_counter()

        train_loss, train_acc = train(
            model, train_loader, optimizer, criterion, device
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)

        message = (
            f"Epoch {epoch + 1:03d}/{epochs} | "
            f"train loss: {train_loss:.4f} | "
            f"train acc: {train_acc:.4f}"
        )

        if val_loader is not None:
            val_loss, val_acc = evaluate(
                model, val_loader, criterion, device
            )

            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            message += (
                f" | val loss: {val_loss:.4f}"
                f" | val acc: {val_acc:.4f}"
            )

        epoch_time = time.perf_counter() - epoch_start
        history["epoch_time"].append(epoch_time)

        message += f" | time: {epoch_time:.2f}s"

        print(message)

    total_time = time.perf_counter() - start_time

    history["total_time"] = total_time

    print(f"\nTotal training time: {total_time:.2f}s ({total_time / 60:.2f} min)")

    return model, history