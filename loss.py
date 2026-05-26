import torch
import torch.nn.functional as F


def clip_loss(logits):

    batch_size = logits.shape[0]

    labels = torch.arange(batch_size).to(logits.device)

    loss_i = F.cross_entropy(logits, labels)

    loss_t = F.cross_entropy(logits.T, labels)

    loss = (loss_i + loss_t) / 2

    return loss