# Portions adapted from https://github.com/declare-lab/conv-emotion.
# Copyright (c) 2019 MLURG. Upstream portions are licensed under the MIT License.
# Modified for CAE-PA; see THIRD_PARTY_NOTICES.md for the full upstream notice.

from utils.randomness import set_seed
from utils.runtime import prepare_run, record_epoch, finish_run
from experiments.losses import MaskedLogitAdjustment, MaskedBalancedSoftmax, MaskedCBLoss, MaskedFocalLoss
import numpy as np
import argparse, time, pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score, classification_report
from models.bclstm import LSTMModel, MaskedNLLLoss
from datasets.bclstm_iemocap import IEMOCAPDataset
import random


def generate_features_simple(model, features, labels, device, alpha=1.0, tau=1.0):
    """
    Simple Gaussian feature generation using Power Law Smoothing.
    features: (N, D) real features (filtered, no padding)
    labels: (N,) real labels (filtered, no padding)
    """
    # 1. Calculate Mean Count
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
                # sigma_sq = sigma^2 * scale
                # sqrt(sigma_sq) = sigma * sqrt(scale)
                
                mu = centers[l]
                std = sigma * torch.sqrt(scales[l])
                
                # Debug
                # print(f"DEBUG Gen: L={l}, Alpha={alpha}, Std={std}, NoiseShape={noise.shape}, MuShape={mu.shape}")
                
                if args.augmentation == 'prototype':
                    noise = torch.randn(num_gen, features.size(1)).to(device)
                    gen = mu.unsqueeze(0) + alpha * std * noise
                else:
                    # Match original PA counts; detached real-feature resampling.
                    pool = features.detach()[labels == l]
                    indices = torch.randint(len(pool), (num_gen,)).to(device)
                    gen = pool[indices]
                    if args.augmentation == 'jitter':
                        noise = torch.randn(num_gen, features.size(1)).to(device)
                        gen = gen + alpha * std * noise
                assert not gen.requires_grad

                model._pa_generated_counts[l] += num_gen
                new_feats.append(gen)
                new_labels.append(torch.full((num_gen,), l, dtype=torch.long).to(device))
                
    if new_feats:
        gen_feats = torch.cat(new_feats, dim=0)
        gen_labels = torch.cat(new_labels, dim=0)
        
        return torch.cat([features, gen_feats], dim=0), torch.cat([labels, gen_labels], dim=0)
        
    return features, labels

def train_or_eval_model(model, loss_function, dataloader, epoch, optimizer=None, train=False, tau=1.0, gen_alpha=1.0):
    losses = []
    preds = []
    labels = []
    masks = []
    alphas, alphas_f, alphas_b = [], [], []
    
    if train:
        model.train()
    else:
        model.eval()
        
    for data in dataloader:
        if train:
            optimizer.zero_grad()
        
        # Unpack: feature, label, umask
        # feature: (Seq, Batch, D)
        # label: (Batch, Seq)  <-- Note change from (Batch)
        # umask: (Batch, Seq)
        features, label, umask = data
        
        if args.cuda:
            features = features.cuda()
            label = label.cuda()
            umask = umask.cuda()
            
        # Model Forward
        log_prob, alpha, alpha_f, alpha_b, hidden = model(features, None, umask)
        # log_prob: (Seq, Batch, C)
        
        # Prepare for Loss
        # Transpose log_prob to (Batch, Seq, C) -> Flatten (Batch*Seq, C)
        lp_ = log_prob.permute(1, 0, 2).contiguous().view(-1, log_prob.size(2))
        
        # Flatten labels (Batch*Seq)
        labels_ = label.view(-1)
        
        # Flatten mask (Batch*Seq)
        mask_ = umask.view(-1)
        
        # Handle Ignore Index (-1) for weighting
        # We need to ensure we don't index self.weight with -1
        # Create a safe label vector for loss computation
        labels_safe = labels_.clone()
        labels_safe[labels_safe == -1] = 0 # Replace with valid index, mask will handle ignoring it
        
        # Check if we have any valid samples
        if mask_.sum() == 0:
            # Skip this batch for training
            if train:
                optimizer.zero_grad() # Just in case
                # No backward
            continue

        # Extract Original Valid Features (Before any augmentation)
        # hidden: (Seq, Batch, D) -> (Batch, Seq, D)
        hidden_perm = hidden.permute(1, 0, 2).contiguous()
        features_flat = hidden_perm.view(-1, hidden.size(2))
        valid_idx = mask_.bool()
        valid_feat_original = features_flat[valid_idx] # (N_valid, D)
        
        # This will be the features used for Compactness Loss
        loss_features = valid_feat_original 

        # Feature Generation (Simple Gaussian)
        if train and args.use_gen and epoch >= args.warmup_gen:
            # Use pre-extracted valid features
            valid_lbl = labels_[valid_idx]
            
            # Generate
            aug_feat, aug_lbl = generate_features_simple(model, valid_feat_original, valid_lbl, features.device, tau=args.tau_pa, alpha=gen_alpha)
            
            # Re-compute logits for augmented batch
            aug_logits = model.smax_fc(aug_feat)
            lp_ = F.log_softmax(aug_logits, dim=1)
            
            # Update labels and mask
            labels_safe = aug_lbl
            mask_ = torch.ones_like(labels_safe).float()
            
            # Update features for Compactness Loss
            loss_features = aug_feat

        # Compute Loss
        if args.control_loss == 'original':
            loss = loss_function(lp_, labels_safe, mask_)
        else:
            # Existing long-tail criteria take raw linear-head logits.
            raw_logits = model.smax_fc(hidden).permute(1, 0, 2).contiguous().view(-1, log_prob.size(2))
            loss = loss_function(raw_logits, labels_safe, mask_)

        
        if torch.isnan(loss):
            print(f"NaN Loss detected at Epoch {epoch}!")
            optimizer.zero_grad()
            continue
        
        # Predictions
        pred_ = torch.argmax(lp_, 1) # (Batch*Seq)
        
        # Filter out masked items for metrics
        mask_bool = mask_.bool()
        valid_preds = pred_[mask_bool].cpu().numpy()
        valid_labels = labels_safe[mask_bool].cpu().numpy()
        
        preds.append(valid_preds)
        labels.append(valid_labels)
        
        # Track Loss
        losses.append(loss.item() * mask_.sum().item())
        
        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        else:
            alphas += alpha
            alphas_f += alpha_f
            alphas_b += alpha_b

    if preds:
        preds  = np.concatenate(preds)
        labels = np.concatenate(labels)
    else:
        return float('nan'), float('nan'), [], [], [], float('nan'), []

    # Safe division
    total_samples = len(preds)
    avg_loss = round(np.sum(losses)/total_samples, 4) if total_samples > 0 else 0.0
    avg_accuracy = round(accuracy_score(labels, preds)*100, 2) if total_samples > 0 else 0.0
    avg_fscore = round(f1_score(labels, preds, average='weighted')*100, 2) if total_samples > 0 else 0.0
    
    return avg_loss, avg_accuracy, labels, preds, None, avg_fscore, [alphas, alphas_f, alphas_b]

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-cuda', action='store_true', default=False, help='does not use GPU')
    parser.add_argument('--lr', type=float, default=0.0001, metavar='LR', help='learning rate')
    parser.add_argument('--l2', type=float, default=0.00001, metavar='L2', help='L2 regularization weight')
    parser.add_argument('--dropout', type=float, default=0.5, metavar='dropout', help='dropout rate')
    parser.add_argument('--batch-size', type=int, default=64, metavar='BS', help='batch size')
    parser.add_argument('--epochs', type=int, default=60, metavar='E', help='number of epochs')
    parser.add_argument('--attention', action='store_true', default=False, help='use attention on top of lstm')
    parser.add_argument('--path', default='IEMOCAP_features/IEMOCAP_features_raw.pkl', help='path to features')
    parser.add_argument('--use_gaussian', action='store_true', default=False, help='use gaussian prototype head')
    parser.add_argument('--use_gen', action='store_true', default=False, help='use feature generation augmentation')
    parser.add_argument('--warmup_gen', type=int, default=40, help='warmup epochs before starting generation')
    # Control flags for Scale and Weight strategies
    parser.add_argument('--deceive_scale', action='store_true', default=False, help='use target mean counts for Gaussian scale (lower penalty for tail)')
    parser.add_argument('--balance_weight', action='store_true', default=False, help='use target mean counts for Loss weight (balanced weights)')
    
    parser.add_argument('--radius_strategy', default='inverse', choices=['inverse', 'fixed'], help='radius strategy')
    parser.add_argument('--save_name', default='best_model_IEMOCAP.pt', help='filename to save the best model')
    parser.add_argument('--scale_factor', type=float, default=1.0, help='scaling factor for inverse strategy')
    parser.add_argument('--tau', type=float, default=1.0, help='Temperature tau for Power Law Smoothing (0 to 1)')
    parser.add_argument('--alpha', type=float, default=1.0, help='Scaling factor alpha for feature generation')
    parser.add_argument('--imbalance_ratio', type=float, default=1.0, help='imbalance ratio (currently disabled for dialogue-level context)')
    parser.add_argument('--seed', type=int, default=42, metavar='SEED', help='random seed')
    parser.add_argument('--num_workers', type=int, default=4, help='number of workers for dataloader')
    parser.add_argument('--pin_memory', action='store_true', default=True, help='pin memory for dataloader')
    parser.add_argument('--tau_pa', type=float, default=0.6)
    parser.add_argument('--augmentation', choices=['prototype','oversample','jitter'], default='prototype')
    parser.add_argument('--control_loss', choices=['original','LA','BSCE','CB-Focal','Focal'], default='original')
    args = parser.parse_args()

    # Set seed before anything else
    set_seed(args.seed)

    args.cuda = torch.cuda.is_available() and not args.no_cuda
    print(args)
    
    if args.imbalance_ratio > 1.0:
        print('Applying a supervision sampling mask while preserving dialogue context.')
    
    # Load Datasets
    print("Initializing Datasets...")
    trainset = IEMOCAPDataset(path=args.path, split='train')
    validset = IEMOCAPDataset(path=args.path, split='valid')
    testset  = IEMOCAPDataset(path=args.path, split='test')
    
    # Apply Sampling Mask to Trainset
    trainset.apply_sampling_mask(args.imbalance_ratio)
    
    train_loader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True, collate_fn=trainset.collate_fn, num_workers=args.num_workers, pin_memory=args.pin_memory)
    valid_loader = DataLoader(validset, batch_size=args.batch_size, shuffle=False, collate_fn=validset.collate_fn, num_workers=args.num_workers, pin_memory=args.pin_memory)
    test_loader  = DataLoader(testset, batch_size=args.batch_size, shuffle=False, collate_fn=testset.collate_fn, num_workers=args.num_workers, pin_memory=args.pin_memory)

    # Dynamic Config Detection
    # Get one batch to check dims
    sample_feat, _, _, _ = trainset[0] # Updated __getitem__ returns 4 values
    D_m = sample_feat.shape[-1]
    print(f"Detected Feature Dimension D_m: {D_m}")
    
    # Detect Classes
    # Scan trainset labels (list of tensors)
    all_labels = []
    for l in trainset.labels:
        all_labels.extend(l.tolist())
    unique_labels = sorted(list(set(all_labels)))
    n_classes = len(unique_labels)
    # Handle potentially missing classes in split or ignored (-1)
    if -1 in unique_labels: n_classes -= 1
    # Assuming labels are 0..N-1
    max_label = max(unique_labels)
    n_classes = max_label + 1
    print(f"Detected Number of Classes: {n_classes} (Max Label: {max_label})")

    D_e = 100
    D_h = 100

    # Class Counts (Weighted by Sampling Mask)
    print("Computing class counts from active samples...")
    class_counts = torch.zeros(n_classes)
    
    # We must iterate loader to respect the mask
    for data in train_loader:
        _, label, umask = data
        # label: (Batch, Seq)
        # umask: (Batch, Seq) - This now includes the sampling mask!
        
        # Flatten
        labels_flat = label.view(-1)
        mask_flat = umask.view(-1)
        
        # Count only where mask is 1
        active_labels = labels_flat[mask_flat == 1]
        
        if len(active_labels) > 0:
            counts = torch.bincount(active_labels.long(), minlength=n_classes)
            class_counts += counts.float()
            
    print(f"Class counts (Active): {class_counts}")
    if args.cuda:
        class_counts = class_counts.cuda()
        
    # Weights
    weights = 1.0 / (class_counts + 1.0)
    weights = weights / weights.sum() * n_classes
    if args.cuda:
        weights = weights.cuda()
    print(f"Class Weights (Original Raw): {weights}")

    # --- Strategy Configuration ---
    # 1. Calculate Target Counts (Power Law Smoothing)
    # T_i = N_max * (N_i / N_max)^tau
    max_count = class_counts.max()
    target_counts = max_count * (class_counts / max_count) ** args.tau
    
    # 2. Determine Scale Strategy (for Gaussian Head)
    if args.deceive_scale:
        print(">> Strategy: Deceived Scale (Using Target Counts for Radius)")
        model_counts = target_counts
    else:
        print(">> Strategy: Raw Scale (Using Raw Counts for Radius)")
        model_counts = class_counts

    # 3. Determine Weight Strategy (for Loss Function)
    if args.balance_weight:
        print(">> Strategy: Balanced Weights (Using Target Counts for Loss)")
        # Recalculate weights based on target_counts
        new_weights = 1.0 / (target_counts + 1.0)
        new_weights = new_weights / new_weights.sum() * n_classes
        if args.cuda:
            new_weights = new_weights.cuda()
        loss_weights = new_weights
    else:
        print(">> Strategy: High/Raw Weights (Using Raw Counts for Loss)")
        loss_weights = weights

    print(f"Final Class Weights Used: {loss_weights}")

    # Model
    model = LSTMModel(D_m, D_e, D_h,
                      n_classes=n_classes,
                      dropout=args.dropout,
                      attention=args.attention,
                      use_gaussian=args.use_gaussian,
                      radius_strategy=args.radius_strategy,
                      class_counts=model_counts,
                      scale_factor=args.scale_factor,
                      projection_dim=None) # Explicitly disable projection for IEMOCAP baseline
    
    if args.cuda:
        model.cuda()

    loss_function = MaskedNLLLoss(weight=loss_weights)
    if args.control_loss != 'original':
        assert not args.use_gaussian and not args.use_gen
        counts_list = class_counts.cpu().tolist()
        if args.control_loss == 'LA': loss_function = MaskedLogitAdjustment(counts_list, tau=1.0)
        elif args.control_loss == 'BSCE': loss_function = MaskedBalancedSoftmax(counts_list, scale=1.0)
        elif args.control_loss == 'CB-Focal': loss_function = MaskedCBLoss(counts_list, beta=0.9999, gamma=2.0)
        elif args.control_loss == 'Focal': loss_function = MaskedFocalLoss(counts_list, gamma=2.0)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2)

    # Training
    best_val_fscore = 0.0
    best_test_res = {}
    all_peak_mems = []
    all_times = []


    prepare_run(globals(), 'iemocap')

    for e in range(args.epochs):
        if args.cuda:
            torch.cuda.reset_peak_memory_stats()
        start_time = time.time()
        train_loss, train_acc, _, _, _, train_fscore, _ = train_or_eval_model(model, loss_function, train_loader, e, optimizer, True, tau=args.tau, gen_alpha=args.alpha)
        valid_loss, valid_acc, val_label, val_pred, _, val_fscore, _ = train_or_eval_model(model, loss_function, valid_loader, e, tau=args.tau, gen_alpha=args.alpha)
        test_loss, test_acc, test_label, test_pred, _, test_fscore, _ = train_or_eval_model(model, loss_function, test_loader, e, tau=args.tau, gen_alpha=args.alpha)

        if val_fscore > best_val_fscore:
            best_val_fscore = val_fscore
            best_test_res = {
                'loss': test_loss,
                'f1': test_fscore,
                'label': test_label,
                'pred': test_pred
            }
            # Save Best Model
            torch.save(model.state_dict(), args.save_name)
            print(f"  >> Saved Best Model to {args.save_name} (Val F1: {best_val_fscore:.2f})")
            
        record_epoch(globals())
        elapsed = time.time()-start_time
        all_times.append(elapsed)
        peak_mem = torch.cuda.max_memory_allocated() / 1024**2 if args.cuda else 0
        all_peak_mems.append(peak_mem)
        print('Epoch {} | Tr L: {:.4f} Tr F1: {:.2f} | Val L: {:.4f} Val F1: {:.2f} | Te L: {:.4f} Te F1: {:.2f} | Peak Mem: {:.2f}MB | Time: {:.2f}'.format(
            e+1, train_loss, train_fscore, valid_loss, val_fscore, test_loss, test_fscore, peak_mem, elapsed))

    print('-'*50)
    print(f'Final Test Performance (Best Val F1: {best_val_fscore:.2f}):')
    print('Loss {} F1-score {}'.format(best_test_res.get('loss'), best_test_res.get('f1')))
    print('Average Peak Mem: {:.2f}MB | Average Epoch Time: {:.2f}s'.format(np.mean(all_peak_mems), np.mean(all_times)))
    
    if best_test_res.get('label') is not None:
        # Standard: 0:hap, 1:sad, 2:neu, 3:ang, 4:exc, 5:fru
        # Mapped: 0:Neutral, 1:Sad, 2:Angry, 3:Happy
        target_names = ['Neutral', 'Sad', 'Angry', 'Happy']
        # Trim target names if n_classes < 4
        target_names = target_names[:n_classes]
        
        print(classification_report(best_test_res['label'], best_test_res['pred'], digits=4, target_names=target_names))
        print(confusion_matrix(best_test_res['label'], best_test_res['pred']))

    finish_run(globals())
