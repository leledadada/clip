import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import FlickrDataset
from models.clip_model import CLIP
from loss import clip_loss


device = "cuda" if torch.cuda.is_available() else "cpu"

dataset = FlickrDataset(
    image_dir="dataset/Images",
    caption_file="dataset/captions.txt"
)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

model = CLIP(embed_dim=256).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-4
)

epochs = 5

for epoch in range(epochs):

    model.train()

    total_loss = 0

    pbar = tqdm(loader)

    for batch in pbar:

        images = batch["image"].to(device)

        input_ids = batch["input_ids"].to(device)

        attention_mask = batch["attention_mask"].to(device)

        logits = model(
            images,
            input_ids,
            attention_mask
        )

        loss = clip_loss(logits)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        pbar.set_description(
            f"Epoch {epoch+1} Loss {loss.item():.4f}"
        )

    avg_loss = total_loss / len(loader)

    print(f"Epoch {epoch+1} Avg Loss {avg_loss:.4f}")

torch.save(model.state_dict(), "clip_model.pth")