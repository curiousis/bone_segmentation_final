import torch
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np


class Fumer(Dataset):
    def __init__(self, dataframe, size):
        self.dataframe = dataframe
        self.size = size

    def __len__(self):
        return self.dataframe.shape[0]

    def __getitem__(self, index):
        sample_data = self.dataframe.iloc[index, :]
        image_path = sample_data.xrays
        mask_path = sample_data.masks

        image_array = cv2.imread(image_path)
        mask_array = cv2.imread(mask_path)

        image_array = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
        mask_array = cv2.cvtColor(mask_array, cv2.COLOR_BGR2GRAY)

        image_tensor = torch.tensor(image_array)
        mask_array = np.expand_dims(mask_array, axis=0)
        mask_array = mask_array.astype("float32") / 255.0
        mask_tensor = torch.from_numpy(mask_array).float()

        image_tensor = (image_tensor.permute(2, 0, 1) / 255).float()

        return image_tensor, mask_tensor
