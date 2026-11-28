from pathlib import Path

from torch.utils.data import DataLoader

from wear_preprocessing.dataloader import WearDataset


if __name__ == "__main__":
    data_path = Path(__file__).parent / "dataset" / "processed"
    filenames = sorted(path.name for path in data_path.glob("*.npz"))

    dataset = WearDataset(data_path, filenames, win=100, stride=50)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    for X, y in dataloader:
        print(f"X: {X.shape}, y: {y.shape}")
        break
