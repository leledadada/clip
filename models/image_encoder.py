import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision.models as models


class ImageEncoder(nn.Module):

    def __init__(self, embed_dim=256):

        super().__init__()

        resnet = models.resnet50(pretrained=True)

        self.backbone = nn.Sequential(
            *list(resnet.children())[:-1]
        )

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.projection = nn.Linear(2048, embed_dim)

    def forward(self, x):

        x = self.backbone(x)

        x = torch.flatten(x, 1)

        x = self.projection(x)

        x = F.normalize(x, dim=1)

        return x