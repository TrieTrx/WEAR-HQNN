import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from wear_preprocessing.dataloader import WearDataset
from models.classical import ShallowDeepConvLSTM
from models.quantum import QuantumShallowDeepConvLSTM
from train import fit


def parse_args():
    parser = argparse.ArgumentParser(description="Train or test WEAR models.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["dummy", "fit"],
        default="dummy",
        help="Run a dummy forward pass or full training.",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["quantum", "classical"],
        default="quantum",
        help="Which model architecture to use.",
    )
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--qlr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.model == "quantum":
        model = QuantumShallowDeepConvLSTM(num_classes=19, channel_hidden=64, lstm_hidden=128)
    else:
        model = ShallowDeepConvLSTM(num_classes=19, channel_hidden=64, lstm_hidden=128)

    if args.mode == "dummy":
        X_dummy = torch.zeros(1, 100, 4, 3, dtype=torch.float32)
        dummy_res = model(X_dummy)
        print("Dummy output shape:", dummy_res.shape)
        return

    # Only load the dataset when actually training
    data_path = Path(__file__).parent / "dataset" / "processed"
    filenames = sorted(path.name for path in data_path.glob("*.npz"))

    dataset_train = WearDataset(data_path, filenames[:-1], win=100, stride=50)
    dataset_val = WearDataset(data_path, filenames[-1:], win=100, stride=50)
    dataloader_train = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True)
    dataloader_val = DataLoader(dataset_val, batch_size=args.batch_size, shuffle=False)

    X_batch, y_batch = next(iter(dataloader_train))
    print("Train batch shapes:", X_batch.shape, y_batch.shape)

    model = torch.compile(model)

    fit(
        model,
        dataloader_train,
        dataloader_val,
        epochs=args.epochs,
        lr=args.lr,
        qlr=args.qlr,
    )


if __name__ == "__main__":
    main()