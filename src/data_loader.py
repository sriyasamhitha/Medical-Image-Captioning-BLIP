import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import os

class MedicalDataset(Dataset):
    def __init__(self, csv_path, img_dir, processor):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.processor = processor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image_path = os.path.join(self.img_dir, row["image"])
        image = Image.open(image_path).convert("RGB")

        caption = str(row["caption"]).lower()

        inputs = self.processor(
            images=image,
            text=caption,
            return_tensors="pt",
            padding="max_length",
            truncation=True
        )

        return {k: v.squeeze() for k, v in inputs.items()}