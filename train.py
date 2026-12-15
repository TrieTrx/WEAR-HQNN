import torch
import torch.nn as nn
import torch.nn.functional as F
import time


@torch.no_grad()
def macro_average_precision(targets, probabilities):
    class_scores = []
    for class_index in range(probabilities.shape[1]):
        scores = probabilities[:, class_index]
        labels = targets[:, class_index].to(torch.bool)
        sorted_scores, order = scores.sort(descending=True)
        sorted_labels = labels[order].to(torch.float32)

        cumulative_true_positives = sorted_labels.cumsum(dim=0)
        group_ends = torch.ones_like(sorted_scores, dtype=torch.bool)
        group_ends[:-1] = sorted_scores[:-1] != sorted_scores[1:]
        end_indices = group_ends.nonzero(as_tuple=True)[0]

        true_positives_at_ends = cumulative_true_positives[end_indices]
        group_true_positives = torch.diff(
            true_positives_at_ends,
            prepend=true_positives_at_ends.new_zeros(1),
        )
        precision_at_ends = true_positives_at_ends / (end_indices + 1)
        average_precision = (
            precision_at_ends * group_true_positives
        ).sum() / labels.sum().clamp_min(1)
        class_scores.append(average_precision)

    return torch.stack(class_scores).mean().item()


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

    all_probs = []
    all_y = []

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        probs = torch.softmax(logits, dim=1)

        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)

        all_probs.append(probs.cpu())
        all_y.append(y.cpu())

    # Combine all validation batches
    all_probs = torch.cat(all_probs)
    all_y = torch.cat(all_y)

    y_onehot = F.one_hot(
        all_y,
        num_classes=all_probs.shape[1]
    )
    map_score = macro_average_precision(y_onehot, all_probs)

    return total_loss / total, correct / total, map_score


def get_class_weights(dataset, num_classes, device):
    labels = torch.tensor(
        [int(dataset[i][1]) for i in range(len(dataset))],
        dtype=torch.long,
    )

    counts = torch.bincount(
        labels,
        minlength=num_classes
    )

    weights = len(labels) / (
        num_classes * counts.clamp(min=1)
    )

    return weights.to(
        device=device,
        dtype=torch.float32
    )


def fit(
    model,
    train_loader,
    val_loader=None,
    epochs=10,
    lr=1e-4,
    qlr=1e-2,
    weight_decay=1e-6,
    device=None,
):
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model = model.to(device)
    model = torch.compile(model)

    num_classes = model.num_classes

    # Class-weighted loss for training
    train_criterion = nn.CrossEntropyLoss(
        weight=get_class_weights(
            train_loader.dataset,
            num_classes,
            device
        ),  
        label_smoothing=0.1
    )

    # Normal loss for validation
    val_criterion = nn.CrossEntropyLoss()

    classical_params = [p for n, p in model.named_parameters() if "qlayer" not in n]
    quantum_params = [p for n, p in model.named_parameters() if "qlayer" in n]

    optimizer = torch.optim.AdamW([
        {"params": classical_params, "lr": lr, "weight_decay": weight_decay},
        {"params": quantum_params,   "lr": qlr, "weight_decay": 0.0},
    ])

    history = {
        "train_loss": [],
        "train_acc": [],
        "epoch_time": [],
    }

    if val_loader is not None:
        history["val_loss"] = []
        history["val_acc"] = []
        history["val_map"] = []

    start_time = time.perf_counter()

    for epoch in range(epochs):
        epoch_start = time.perf_counter()

        # -------------------------
        # Training
        # -------------------------
        train_loss, train_acc = train(
            model,
            train_loader,
            optimizer,
            train_criterion,
            device
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)

        message = (
            f"Epoch {epoch + 1:03d}/{epochs} | "
            f"train loss: {train_loss:.4f} | "
            f"train acc: {train_acc:.4f}"
        )

        # -------------------------
        # Validation
        # -------------------------
        if val_loader is not None:
            val_loss, val_acc, val_map = evaluate(
                model,
                val_loader,
                val_criterion,
                device
            )

            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["val_map"].append(val_map)

            message += (
                f" | val loss: {val_loss:.4f}"
                f" | val acc: {val_acc:.4f}"
                f" | val mAP: {val_map:.4f}"
            )

        # -------------------------
        # Timing
        # -------------------------
        epoch_time = time.perf_counter() - epoch_start

        history["epoch_time"].append(epoch_time)

        message += f" | time: {epoch_time:.2f}s"

        print(message)

    total_time = time.perf_counter() - start_time

    history["total_time"] = total_time

    print(
        f"\nTotal training time: "
        f"{total_time:.2f}s "
        f"({total_time / 60:.2f} min)"
    )

    return model, history