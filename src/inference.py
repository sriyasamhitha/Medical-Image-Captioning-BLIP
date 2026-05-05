from PIL import Image
from src.model.blip_model import BLIPCaptioner
import pandas as pd
import os

def main():
    df = pd.read_csv("data/captions/train.csv")
    image_name = df.iloc[0]["image"]

    image_path = os.path.join("data", "raw", image_name)

    print("Using image:", image_path)

    image = Image.open(image_path).convert("RGB")

    model = BLIPCaptioner()
    caption = model.generate(image)

    print("\nGenerated Caption:")
    print(caption)

    print("\nGround Truth Caption:")
    print(df.iloc[0]["caption"])

if __name__ == "__main__":
    main()