# Portions adapted from https://github.com/declare-lab/conv-emotion.
# Copyright (c) 2019 MLURG. Upstream portions are licensed under the MIT License.
# Modified for CAE-PA; see THIRD_PARTY_NOTICES.md for the full upstream notice.

import torch
from torch import nn

class MaskedNLLLoss(nn.Module):

    def __init__(self, weight=None):
        super(MaskedNLLLoss, self).__init__()
        self.weight = weight
        self.loss = nn.NLLLoss(weight=weight,
                               reduction='sum')

    def forward(self, pred, target, mask):
        """
        pred -> batch*seq_len, n_classes
        target -> batch*seq_len
        mask -> batch, seq_len
        """
        mask_ = mask.view(-1,1) # batch*seq_len, 1
        if type(self.weight)==type(None):
            loss = self.loss(pred*mask_, target)/(torch.sum(mask) + 1e-8)
        else:
            loss = self.loss(pred*mask_, target)\
                            /(torch.sum(self.weight[target]*mask_.squeeze()) + 1e-8)
        return loss
