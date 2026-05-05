import torch
from torch.utils.data import DataLoader
from src.data_loader import MedicalDataset
from src.model.blip_model import BLIPCaptioner

def train():
    wrapper = BLIPCaptioner()
    model = wrapper.model
    processor = wrapper.processor

    dataset = MedicalDataset(
        "data/captions/train.csv",
        "data/raw",
        processor
    )

    loader = DataLoader(dataset, batch_size=2, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.train()

    for epoch in range(2):
        total_loss = 0

        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(
                input_ids=batch["input_ids"],
                pixel_values=batch["pixel_values"],
                labels=batch["input_ids"]
            )

            loss = outputs.loss
            loss.backward()

            optimizer.step()
            optimizer.zero_grad()

            total_loss += loss.item()

        print(f"Epoch {epoch+1} Loss: {total_loss/len(loader)}")

    torch.save(model.state_dict(), "outputs/models/blip_finetuned.pt")

if __name__ == "__main__":
    train()