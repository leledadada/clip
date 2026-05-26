import torch
from PIL import Image
from torchvision import transforms

from transformers import AutoTokenizer

from models.clip_model import CLIP
# 图文检索

device = "cuda" if torch.cuda.is_available() else "cpu"

model = CLIP(embed_dim=256).to(device)

model.load_state_dict(
    torch.load("clip_model.pth")
)

model.eval()

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

captions = [
    "a dog running",
    "a child playing",
    "a man riding bicycle"
]

image = Image.open("test.jpg").convert("RGB")

image = transform(image).unsqueeze(0).to(device)

with torch.no_grad():

    image_feature = model.image_encoder(image)

    tokens = tokenizer(
        captions,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )

    input_ids = tokens["input_ids"].to(device)

    attention_mask = tokens["attention_mask"].to(device)

    text_features = model.text_encoder(
        input_ids,
        attention_mask
    )

    similarity = image_feature @ text_features.T

    best_idx = similarity.argmax(dim=1)

    print("预测文本：")

    print(captions[best_idx])