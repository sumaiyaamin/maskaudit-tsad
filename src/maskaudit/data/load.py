import numpy as np
import pandas as pd
from pathlib import Path


def load_smd(root, machine):
    root = Path(root) / "ServerMachineDataset"
    tr = np.loadtxt(root / "train" / f"{machine}.txt", delimiter=",", dtype=np.float64)
    te = np.loadtxt(root / "test" / f"{machine}.txt", delimiter=",", dtype=np.float64)
    y = np.loadtxt(root / "test_label" / f"{machine}.txt", dtype=np.int64)
    return tr, te, y


def load_psm(root):
    root = Path(root) / "PSM"
    tr = pd.read_csv(root / "train.csv").drop(columns=["timestamp_(min)"], errors="ignore")
    te = pd.read_csv(root / "test.csv").drop(columns=["timestamp_(min)"], errors="ignore")
    y = pd.read_csv(root / "test_label.csv")["label"].to_numpy()
    return tr.to_numpy(np.float64), te.to_numpy(np.float64), y
