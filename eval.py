import torch
import pandas as pd
import cv2
import numpy as np
from model import UNetLext

# Load CSV
df = pd.read_csv("data/CSVs/test.csv")

# Load model
model = UNetLext()
model.load_state_dict(torch.load("best_model.pth", map_location="cpu"))
model.eval()


def preprocess_image(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256))
    img = img / 255.0
    return torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0)


for idx, row in df.iterrows():
    xray_path = row["xrays"]
    mask_path = row["masks"]

    img = preprocess_image(xray_path)

    with torch.no_grad():
        pred = model(img)

    # Convert to binary mask
    pred_mask = pred.squeeze().numpy()
    pred_mask = (pred_mask > 0.5).astype("uint8") * 255

    # Save output
    output_path = f"predictions/pred_{idx}.png"
    cv2.imwrite(output_path, pred_mask)

    print(f"Saved: {output_path}")
