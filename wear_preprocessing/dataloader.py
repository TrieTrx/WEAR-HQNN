from torch.utils.data import Dataset
import numpy as np
import torch 
import json

class WearDataset(Dataset) :
    def __init__(self, path, filenames, win=100, stride=50) :
        self.path = path
        self.filenames = filenames
        self.win = win
        self.stride = stride
        self.l2i = {'NULL': 0, 'bench-dips': 1, 'burpees': 2, 'jogging': 3, 'jogging (butt-kicks)': 4, 'jogging (rotating arms)': 5, 'jogging (sidesteps)': 6, 'jogging (skipping)': 7, 'lunges': 8, 'lunges (complex)': 9, 'push-ups': 10, 'push-ups (complex)': 11, 'sit-ups': 12, 'sit-ups (complex)': 13, 'stretching (hamstrings)': 14, 'stretching (lumbar rotation)': 15, 'stretching (lunging)': 16, 'stretching (shoulders)': 17, 'stretching (triceps)': 18}
        self.data = {}
        self.datapoints = []
        for filename in filenames :
            filename = filename.split(".")[0]
            np_cache = np.load(path / f"{filename}.npz")
            x = np_cache["x"].astype(np.float32)
            self.data[filename] = x

            with open(path / f"{filename}.json") as f:
                 intervals = json.load(f)
            for interval in intervals :
                start, end, label = interval["start"], interval["end"], interval["label"]
                label = self.l2i[label]
                for i in range(start, end, stride) :
                    if i + win - 1 > end : break
                    self.datapoints.append((filename, i, label))

    def __len__(self) :
        return len(self.datapoints)
    
    def __getitem__(self, idx) :
        filename, i, label = self.datapoints[idx]
        X = torch.from_numpy(self.data[filename][i : i + self.win])
        y = torch.tensor(label, dtype=torch.long)
        return X, y
