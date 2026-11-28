import pandas as pd
import os

def find_actions_intervals(df: pd.DataFrame, filename: str) :
    filename = filename.split(".")[0]
    start_list = df["label"][df["label"] != df["label"].shift(periods=1)].index.tolist()
    end_list = df["label"][df["label"] != df["label"].shift(periods=-1)].index.tolist()
    labels = df["label"].fillna("NULL")
    intervals = [{
        "filename": filename,
        "start": start,
        "end": end,
        "label": df.loc[start, "label"]
    } for start, end in zip(start_list, end_list)]
    return intervals

def find_intervals_df(RAW_PATH, filenames) :
    full_intervals = []
    for filename in filenames :
        df = pd.read_csv(os.path.join(RAW_PATH, filename), low_memory=False)
        df["label"] = df["label"].fillna("NULL")
        intervals = find_actions_intervals(df, filename)
        full_intervals += intervals

    return full_intervals