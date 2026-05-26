import torch
import torch.nn as nn

from models.image_encoder import ImageEncoder
from models.text_encoder import TextEncoder


class CLIP(nn.Module):

    def __init__(self, embed_dim=256):

        super().__init__()

        self.image_encoder = ImageEncoder(embed_dim)

        self.text_encoder = TextEncoder(embed_dim)

        self.temperature = 0.07

    def forward(
        self,
        images,
        input_ids,
        attention_mask
    ):

        image_features = self.image_encoder(images)

        text_features = self.text_encoder(
            input_ids,
            attention_mask
        )

        logits = (
            image_features @ text_features.T
        ) / self.temperature

        return logits