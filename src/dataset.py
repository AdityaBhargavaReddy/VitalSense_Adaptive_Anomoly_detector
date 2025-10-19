import numpy as np
import torch
from torch.utils.data import Dataset

class VitalWindowDataset(Dataset):
    def __init__(self, df, features=['HR','SpO2','RR','SysBP'], window_size=30, stride=1):
        self.features = features
        arr = df[features].values.astype('float32')
        self.windows = []
        for i in range(0, len(arr) - window_size + 1, stride):
            w = arr[i:i+window_size]
            self.windows.append(w)
        self.windows = np.stack(self.windows) if len(self.windows)>0 else np.zeros((0,window_size,len(features)),dtype='float32')

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        x = self.windows[idx]
        return torch.from_numpy(x)
