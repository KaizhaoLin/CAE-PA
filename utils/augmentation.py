import torch

def generate_features_simple(model, features, labels, device, alpha=1.0, tau=1.0):
    """
    Simple Gaussian feature generation using Power Law Smoothing.
    features: (N, D) real features (filtered, no padding)
    labels: (N,) real labels (filtered, no padding)
    """
    # 1. Calculate Counts
    unique_labels = labels.unique()
    counts = {}
    valid_labels = []
    
    # Filter out -1 if present
    for l in unique_labels:
        if l.item() != -1:
            counts[l.item()] = (labels == l).sum().item()
            valid_labels.append(l.item())
            
    if not counts:
        return features, labels
        
    # --- Power Law Logic ---
    # Max Count N_max
    max_count = max(counts.values())
    
    # 2. Get Prototypes
    # Ensure model has GaussianPrototypeHead
    if not hasattr(model, 'smax_fc') or not hasattr(model.smax_fc, 'centers'):
        return features, labels
        
    centers = model.smax_fc.centers.detach() # (C, D)
    sigma = model.smax_fc.sigma.detach() # scalar
    scales = model.smax_fc.scale.detach() # (C,)
    
    new_feats = []
    new_labels = []
    
    # 3. Generate
    for l in valid_labels:
        c = counts[l]
        if c < max_count:
            # T_i = N_max * (N_i / N_max)^tau
            ratio = c / max_count
            target_count = max_count * (ratio ** tau)
            num_gen = int(target_count - c)
            
            if num_gen > 0:
                # mu + alpha * sqrt(sigma_sq) * noise
                mu = centers[l]
                std = sigma * torch.sqrt(scales[l])
                
                noise = torch.randn(num_gen, features.size(1)).to(device)
                gen = mu.unsqueeze(0) + alpha * std * noise
                
                new_feats.append(gen)
                new_labels.append(torch.full((num_gen,), l, dtype=torch.long).to(device))
                
    if new_feats:
        gen_feats = torch.cat(new_feats, dim=0)
        gen_labels = torch.cat(new_labels, dim=0)
        
        return torch.cat([features, gen_feats], dim=0), torch.cat([labels, gen_labels], dim=0)
        
    return features, labels
