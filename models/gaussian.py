import math
import torch
from torch import nn

class GaussianPrototypeHead(nn.Module):
    def __init__(self, input_dim, num_classes, class_counts=None, radius_strategy='inverse', scale_factor=1.0):
        super(GaussianPrototypeHead, self).__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.radius_strategy = radius_strategy
        
        # Initialize centers
        self.centers = nn.Parameter(torch.randn(num_classes, input_dim))
        nn.init.xavier_uniform_(self.centers)
        
        # Base variance (learnable)
        self.sigma = nn.Parameter(torch.tensor(1.0))
        
        # Calculate scale based on strategy
        if self.radius_strategy == 'inverse' and class_counts is not None:
            # Scale = 1 + lambda / log(Count + 1)
            # Use fixed scale_factor (lambda) as requested
            if not torch.is_tensor(class_counts):
                class_counts = torch.tensor(class_counts, dtype=torch.float)
            scale = 1.0 + scale_factor / torch.log(class_counts + 1.0)
        else:
            # Fixed strategy or no counts provided
            scale = torch.ones(num_classes)
            
        self.register_buffer('scale', scale)

    def forward(self, x):
        # x: (..., input_dim)
        original_shape = x.shape
        x_flat = x.view(-1, self.input_dim) # (N, D)
        
        # Distances: (N, C)
        # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 <x, c>
        x_sq = torch.sum(x_flat ** 2, dim=1, keepdim=True) # (N, 1)
        c_sq = torch.sum(self.centers ** 2, dim=1) # (C,)
        dist = x_sq + c_sq - 2 * torch.mm(x_flat, self.centers.t()) # (N, C)
        
        # Variance: sigma^2 * scale
        # scale is (C,) fixed buffer
        variances = (self.sigma ** 2) * self.scale # (C,)
        
        # NLL = 0.5 * (dist / var + D * log(2 * pi * var))
        const_term = self.input_dim * torch.log(2 * torch.tensor(math.pi))
        
        # --- Block Variance Cheating ---
        # Detach the log_variance term to prevent the model from minimizing NLL 
        # by simply manipulating the variance (sigma) to decrease the regularization term.
        # This forces the model to minimize the distance term (feature alignment).
        log_var = torch.log(variances).detach() # (C,)
        
        nll = 0.5 * (dist / variances + self.input_dim * log_var + const_term) # (N, C)
        
        # Logits = -NLL
        logits = -nll
        
        # Reshape back to (..., C)
        output_shape = original_shape[:-1] + (self.num_classes,)
        logits = logits.view(*output_shape)
        
        return logits
