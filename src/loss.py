"""Training losses, trimmed from MadCLIP's loss.py (MIT, Copyright (c) 2024 MediaBrain-SJTU).

Kept: Focal and Dice pixel losses and the sigmoid detection loss with mean pooling over tokens,
which is the setting MadCLIP trains with. The softmax / "both" losses and max pooling are not used here.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal loss on per-pixel class probabilities [B, C, H, W] with label smoothing (gamma 2, smooth 1e-5).
    From https://github.com/Hsuxu/Loss_ToolBox-PyTorch (via MadCLIP), with the unused options removed.
    """

    def __init__(self, gamma=2, smooth=1e-5):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logit, target):
        num_class = logit.shape[1]
        logit = logit.view(logit.size(0), logit.size(1), -1)
        logit = logit.permute(0, 2, 1).contiguous()
        logit = logit.view(-1, logit.size(-1))
        target = torch.squeeze(target, 1)
        target = target.view(-1, 1)

        alpha = torch.ones(num_class, 1).to(logit.device)
        idx = target.cpu().long()
        one_hot_key = torch.FloatTensor(target.size(0), num_class).zero_()
        one_hot_key = one_hot_key.scatter_(1, idx, 1).to(logit.device)
        one_hot_key = torch.clamp(
            one_hot_key, self.smooth / (num_class - 1), 1.0 - self.smooth
        )
        pt = (one_hot_key * logit).sum(1) + self.smooth
        logpt = pt.log()

        alpha = torch.squeeze(alpha[idx])
        loss = -1 * alpha * torch.pow((1 - pt), self.gamma) * logpt
        return loss.mean()


class BinaryDiceLoss(nn.Module):
    def __init__(self):
        super(BinaryDiceLoss, self).__init__()

    def forward(self, input, targets):
        N = targets.size()[0]
        smooth = 1
        input_flat = input.view(N, -1)
        targets_flat = targets.view(N, -1)
        intersection = input_flat * targets_flat
        N_dice_eff = (2 * intersection.sum(1) + smooth) / (
            input_flat.sum(1) + targets_flat.sum(1) + smooth
        )
        loss = 1 - N_dice_eff.sum() / N
        return loss


class Loss_detection(nn.Module):
    """MadCLIP's sigmoid (SigLIP-style) detection loss, token scores mean-pooled, plus the matching scoring:
    logits [B, L, 2] with [..., 0] = normal and [..., 1] = abnormal."""

    def __init__(self, img_size):
        super(Loss_detection, self).__init__()
        self.img_size = img_size
        self.log_sigmoid = nn.LogSigmoid()

    def forward(self, logits, labels):
        labels = (2.0 * labels - 1.0).unsqueeze(-1)  # {0, 1} -> {-1, +1}, [B, 1]
        label_all = torch.cat(
            [-1 * labels, labels], dim=1
        )  # [B, 2]: [:, 0] normality, [:, 1] abnormality
        loss_each = self.log_sigmoid(label_all.unsqueeze(1) * logits)  # [B, L, 2]
        return -torch.mean(torch.sum(torch.mean(loss_each, dim=1), dim=-1))

    def validation(self, logits):
        """Image anomaly score [B] = mean over tokens of softmax(logits)[..., 1]."""
        return torch.mean(F.softmax(logits, dim=-1)[:, :, 1], dim=1)

    def sync_AS(self, logits):
        """Token logits [B, L, 2] -> per-pixel class probabilities [B, 2, img_size, img_size]."""
        B, L, C = logits.shape
        H = int(np.sqrt(L))
        logits = F.interpolate(
            logits.permute(0, 2, 1).view(B, C, H, H),
            size=self.img_size,
            mode="bilinear",
            align_corners=True,
        )
        return torch.softmax(logits, dim=1)
