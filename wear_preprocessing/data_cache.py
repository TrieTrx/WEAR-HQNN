from pathlib import Path
import pandas as pd
import numpy as np
import os
import json

DATASET_PATH = Path("/home/triet/Work/UROP/WEAR-HQNN/dataset")
RAW_PATH = DATASET_PATH / "raw"
CACHE_PATH = DATASET_PATH / "processed"

LIMB_COLS = [
    ["right_arm_acc_x", "right_arm_acc_y", "right_arm_acc_z"],
    ["left_arm_acc_x",  "left_arm_acc_y",  "left_arm_acc_z"],
    ["right_leg_acc_x", "right_leg_acc_y", "right_leg_acc_z"],
    ["left_leg_acc_x",  "left_leg_acc_y",  "left_leg_acc_z"],
]
FLAT_COLS = [col for limb in LIMB_COLS for col in limb]

def find_actions_intervals(df: pd.DataFrame) :
    start_list = df["label"][df["label"] != df["label"].shift(periods=1)].index.tolist()
    end_list = df["label"][df["label"] != df["label"].shift(periods=-1)].index.tolist()
    labels = df["label"].fillna("NULL")
    intervals = [{
        "start": start,
        "end": end,
        "label": labels[start]
    } for start, end in zip(start_list, end_list)]
    return intervals

def cache_all(RAW_PATH, filenames) :
    for filename in filenames:
        df = (
            pd.read_csv(os.path.join(RAW_PATH, filename), low_memory=False)
            .dropna(subset=FLAT_COLS)
            .reset_index(drop=True)
        )

        name = filename.split(".")[0]

        #Cache csv
        x = df[FLAT_COLS].to_numpy(dtype=np.float32).reshape(-1, 4, 3)
        np.savez(CACHE_PATH / f"{name}.npz", x=x)

        #Cache interval
        df["label"] = df["label"].fillna("NULL")
        intervals = find_actions_intervals(df)
        with open(CACHE_PATH / f"{name}.json", "w") as f:
            json.dump(intervals, f, indent=4)
        print(f"Cached {name}: x={x.shape}, sensor_nans={np.isnan(x).sum()}")

cache_all(RAW_PATH, os.listdir(RAW_PATH))