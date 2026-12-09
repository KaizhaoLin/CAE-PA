import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedLogitAdjustment(nn.Module):
    def __init__(self, cls_num_list, tau=0.3): # 降级：降低 tau
        super(MaskedLogitAdjustment, self).__init__()
        cls_num_list = torch.tensor(cls_num_list).float()
        priors = cls_num_list / cls_num_list.sum()
        self.log_priors = torch.log(priors + 1e-9)
        self.tau = tau

    def forward(self, logits, target, mask):
        logits_flat = logits.reshape(-1, logits.size(-1))
        target_flat = target.reshape(-1)
        mask_flat = mask.reshape(-1)
        target_safe = target_flat.clone(); target_safe[target_safe == -1] = 0
        adjusted_logits = logits_flat + self.tau * self.log_priors.to(logits.device)
        loss = F.cross_entropy(adjusted_logits, target_safe, reduction='none')
        return (loss * mask_flat).sum() / (mask_flat.sum() + 1e-8)

class MaskedBalancedSoftmax(nn.Module):
    def __init__(self, cls_num_list, scale=0.2): # 降级：引入缩放因子
        super(MaskedBalancedSoftmax, self).__init__()
        self.cls_num_list = torch.tensor(cls_num_list).float()
        self.scale = scale

    def forward(self, logits, target, mask):
        logits_flat = logits.reshape(-1, logits.size(-1))
        target_flat = target.reshape(-1)
        mask_flat = mask.reshape(-1)
        target_safe = target_flat.clone(); target_safe[target_safe == -1] = 0
        # 只保留 20% 的对数先验补偿
        adjusted_logits = logits_flat + self.scale * torch.log(self.cls_num_list + 1e-9).to(logits.device)
        loss = F.cross_entropy(adjusted_logits, target_safe, reduction='none')
        return (loss * mask_flat).sum() / (mask_flat.sum() + 1e-8)

class MaskedCBLoss(nn.Module):
    def __init__(self, cls_num_list, beta=0.9, gamma=0.5): # 降级：降低 beta 和 gamma
        super(MaskedCBLoss, self).__init__()
        self.gamma = gamma
        cls_num_list = np.array(cls_num_list)
        eff_num = (1.0 - np.power(beta, cls_num_list)) / (1.0 - beta)
        weights = 1.0 / eff_num
        weights = weights / np.sum(weights) * len(cls_num_list)
        self.cb_weights = torch.tensor(weights).float()

    def forward(self, logits, target, mask):
        logits_flat = logits.reshape(-1, logits.size(-1))
        target_flat = target.reshape(-1); mask_flat = mask.reshape(-1)
        target_safe = target_flat.clone(); target_safe[target_safe == -1] = 0
        ce_loss = F.cross_entropy(logits_flat, target_safe, reduction='none')
        pt = torch.exp(-ce_loss); focal_weight = (1 - pt) ** self.gamma
        w_t = self.cb_weights.to(logits.device)[target_safe]
        loss = w_t * focal_weight * ce_loss
        return (loss * mask_flat).sum() / (mask_flat.sum() + 1e-8)

class MaskedFocalLoss(nn.Module):
    def __init__(self, cls_num_list, gamma=0.5): # 降级：降低 gamma
        super(MaskedFocalLoss, self).__init__()
        self.gamma = gamma
        cls_num_list = torch.tensor(cls_num_list).float()
        self.alpha = 1.0 / (cls_num_list + 1e-9)
        self.alpha = self.alpha / self.alpha.mean()

    def forward(self, logits, target, mask):
        logits_flat = logits.reshape(-1, logits.size(-1))
        target_flat = target.reshape(-1); mask_flat = mask.reshape(-1)
        target_safe = target_flat.clone(); target_safe[target_safe == -1] = 0
        ce_loss = F.cross_entropy(logits_flat, target_safe, reduction='none')
        pt = torch.exp(-ce_loss); focal_weight = (1 - pt) ** self.gamma
        alpha_t = self.alpha.to(logits.device)[target_safe]
        loss = alpha_t * focal_weight * ce_loss
        return (loss * mask_flat).sum() / (mask_flat.sum() + 1e-8)
