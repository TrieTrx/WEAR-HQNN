import argparse
import csv
from datetime import datetime
import random
from statistics import mean, stdev
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from wear_preprocessing.dataloader import WearDataset
from models.classical import ShallowDeepConvLSTM
from models.quantum import QuantumSELShallowDeepConvLSTM, QuantumShallowDeepConvLSTM
from train import fit


def parse_args():
    parser = argparse.ArgumentParser(description="Train or test WEAR models.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["dummy", "fit", "logo"],
        default="dummy",
        help="Run a dummy forward pass, a single train/validation split, or leave-one-subject-out evaluation.",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["quantum", "quantum-sel", "classical"],
        default="quantum",
        help="Which model architecture to use (quantum-sel uses a Strongly Entangling Layer).",
    )
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--qlr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for training; LOGO uses the same fold-specific seeds across models.",
    )
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_model(model_name):
    quantum_models = {
        "quantum": QuantumShallowDeepConvLSTM,
        "quantum-sel": QuantumSELShallowDeepConvLSTM,
    }
    if model_name in quantum_models:
        return quantum_models[model_name](
            num_classes=19,
            channel_hidden=64,
            lstm_hidden=64,
        )
    return ShallowDeepConvLSTM(
        num_classes=19, channel_hidden=64, lstm_hidden=64
    )


def save_logo_results(fold_metrics, model_name, seed):
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = output_dir / f"logo_{model_name}_seed{seed}_{timestamp}.csv"

    accuracies = [accuracy for _, accuracy, _ in fold_metrics]
    map_scores = [map_score for _, _, map_score in fold_metrics]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["subject", "accuracy", "mAP"])
        writer.writerows(fold_metrics)
        writer.writerow(["mean", mean(accuracies), mean(map_scores)])
        writer.writerow(
            ["standard_deviation", stdev(accuracies), stdev(map_scores)]
        )

    return output_path


def save_training_history(history_runs, mode, model_name, seed):
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = output_dir / (
        f"{mode}_history_{model_name}_seed{seed}_{timestamp}.csv"
    )
    fieldnames = [
        "fold",
        "subject",
        "seed",
        "epoch",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "val_map",
        "epoch_time",
        "total_time",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for fold, subject, fold_seed, history in history_runs:
            for epoch, train_loss in enumerate(history["train_loss"], start=1):
                writer.writerow(
                    {
                        "fold": fold,
                        "subject": subject,
                        "seed": fold_seed,
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "train_acc": history["train_acc"][epoch - 1],
                        "val_loss": history["val_loss"][epoch - 1],
                        "val_acc": history["val_acc"][epoch - 1],
                        "val_map": history["val_map"][epoch - 1],
                        "epoch_time": history["epoch_time"][epoch - 1],
                        "total_time": history["total_time"],
                    }
                )

    return output_path


def main():
    args = parse_args()

    if args.mode == "dummy":
        model = create_model(args.model)
        X_dummy = torch.zeros(1, 100, 4, 3, dtype=torch.float32)
        dummy_res = model(X_dummy)
        print("Dummy output shape:", dummy_res.shape)
        return

    # Only load the dataset when actually training
    data_path = Path(__file__).parent / "dataset" / "processed"
    filenames = sorted(path.name for path in data_path.glob("*.npz"))

    if args.mode == "fit":
        seed_everything(args.seed)
        model = create_model(args.model)
        dataset_train = WearDataset(data_path, filenames[:-1], win=100, stride=50)
        dataset_val = WearDataset(data_path, filenames[-1:], win=100, stride=50)
        dataloader_train = DataLoader(
            dataset_train,
            batch_size=args.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(args.seed),
        )
        dataloader_val = DataLoader(
            dataset_val, batch_size=args.batch_size, shuffle=False
        )

        X_batch, y_batch = next(iter(dataloader_train))
        print("Train batch shapes:", X_batch.shape, y_batch.shape)

        _, history = fit(
            model,
            dataloader_train,
            dataloader_val,
            epochs=args.epochs,
            lr=args.lr,
            qlr=args.qlr,
        )
        history_path = save_training_history(
            [(None, Path(filenames[-1]).stem, args.seed, history)],
            args.mode,
            args.model,
            args.seed,
        )
        print(f"Training history saved to {history_path}")
        return

    fold_metrics = []
    history_runs = []
    for fold, heldout_filename in enumerate(filenames, start=1):
        fold_seed = args.seed + fold - 1
        seed_everything(fold_seed)
        subject = Path(heldout_filename).stem
        train_filenames = [name for name in filenames if name != heldout_filename]
        dataset_train = WearDataset(data_path, train_filenames, win=100, stride=50)
        dataset_test = WearDataset(data_path, [heldout_filename], win=100, stride=50)
        dataloader_train = DataLoader(
            dataset_train,
            batch_size=args.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(fold_seed),
        )
        dataloader_test = DataLoader(
            dataset_test, batch_size=args.batch_size, shuffle=False
        )

        print(f"\nLOGO fold {fold}/{len(filenames)}: held out {subject}")
        _, history = fit(
            create_model(args.model),
            dataloader_train,
            dataloader_test,
            epochs=args.epochs,
            lr=args.lr,
            qlr=args.qlr,
        )
        history_runs.append((fold, subject, fold_seed, history))
        fold_metrics.append(
            (
                subject,
                history["val_acc"][-1],
                history["val_map"][-1],
            )
        )

    print("\nLOGO final-epoch results")
    for subject, accuracy, map_score in fold_metrics:
        print(f"{subject}: accuracy={accuracy:.4f}, mAP={map_score:.4f}")
    accuracies = [accuracy for _, accuracy, _ in fold_metrics]
    map_scores = [map_score for _, _, map_score in fold_metrics]
    print(
        f"Mean +/- SD across subjects: "
        f"accuracy={mean(accuracies):.4f} ± {stdev(accuracies):.4f}, "
        f"mAP={mean(map_scores):.4f} ± {stdev(map_scores):.4f}"
    )
    output_path = save_logo_results(fold_metrics, args.model, args.seed)
    print(f"LOGO results saved to {output_path}")
    history_path = save_training_history(
        history_runs, args.mode, args.model, args.seed
    )
    print(f"LOGO training history saved to {history_path}")


if __name__ == "__main__":
    main()