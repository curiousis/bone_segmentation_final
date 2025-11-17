from args import get_args
import torch
from torch.utils.data import DataLoader
import cv2
import os
from dataset import Fumer
import pandas as pd
from model import UNetLext
from trainer import train_model

arguments = get_args()
train_data_path = os.path.join(arguments.csv_dir, "train.csv")
val_data_path = os.path.join(arguments.csv_dir, "val.csv")

train_csv = pd.read_csv(train_data_path)
val_csv = pd.read_csv(val_data_path)


train_data = Fumer(train_csv, 488)
val_data = Fumer(val_csv, 488)

train_loader = DataLoader(train_data, batch_size=arguments.batch_size, shuffle=True)


val_loader = DataLoader(val_data, batch_size=arguments.batch_size)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UNetLext(input_channels=3, output_channels=1)

model.to(device=device)


model = train_model(
    model, train_loader=train_loader, val_loader=val_loader, device=device
)

torch.save(model.state_dict(), "./best_model.pth")
