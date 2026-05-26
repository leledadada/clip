import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel


class TextEncoder(nn.Module):

    def __init__(self, embed_dim=256):

        super().__init__()

        self.bert = AutoModel.from_pretrained(
            "distilbert-base-uncased"
        )

        for p in self.bert.parameters():
            p.requires_grad = False

        self.projection = nn.Linear(768, embed_dim)

    def forward(self, input_ids, attention_mask):

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        cls_feature = outputs.last_hidden_state[:, 0, :]

        x = self.projection(cls_feature)

        x = F.normalize(x, dim=1)

        return x