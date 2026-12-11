from pathlib import Path
import torch

from torch.utils.data import DataLoader

from wear_preprocessing.dataloader import WearDataset
from models.classical import ShallowDeepConvLSTM
from models.quantum import QuantumShallowDeepConvLSTM
from train import fit


if __name__ == "__main__":
    data_path = Path(__file__).parent / "dataset" / "processed"
    filenames = sorted(path.name for path in data_path.glob("*.npz"))

    dataset_train = WearDataset(data_path, filenames[:-1], win=100, stride=50)
    dataset_val = WearDataset(data_path, filenames[-1:], win=100, stride=50)
    dataloader_train = DataLoader(dataset_train, batch_size=32, shuffle=True)
    dataloader_val = DataLoader(dataset_val, batch_size=32, shuffle=False)

    X_batch, y_batch = next(iter(dataloader_train))
    print(X_batch.shape)
    print(y_batch.shape)

    model = QuantumShallowDeepConvLSTM(num_classes=19, channel_hidden=64, lstm_hidden=128)

    # X_dummy = torch.zeros(1, 100, 4, 3, dtype=torch.float32)
    # dummy_res = model(X_dummy)

    fit(model, dataloader_train, dataloader_val, epochs=5)