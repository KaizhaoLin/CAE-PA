# Portions adapted from https://github.com/declare-lab/conv-emotion.
# Copyright (c) 2019 MLURG. Upstream portions are licensed under the MIT License.
# Modified for CAE-PA; see THIRD_PARTY_NOTICES.md for the full upstream notice.

from utils.randomness import set_seed
from utils.runtime import prepare_run, record_epoch, finish_run
from experiments.controls import record_budget, weight_only_loss
import numpy as np
import argparse, time, pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score, classification_report
from datasets.bclstm_meld import MELDDataset, AlignedMELDDataset, DialogueMELDDataset
from models.bclstm import LSTMModel, MaskedNLLLoss
import random
import os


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
                
                if args.augmentation == 'prototype':
                    noise = torch.randn(num_gen, features.size(1)).to(device)
                    gen = mu.unsqueeze(0) + alpha * std * noise
                else:
                    pool = features.detach()[labels == l]
                    indices = torch.randint(len(pool), (num_gen,)).to(device)
                    gen = pool[indices]
                    if args.augmentation == 'jitter':
                        noise = torch.randn(num_gen, features.size(1)).to(device)
                        gen = gen + alpha * std * noise
                assert not gen.requires_grad
                
                new_feats.append(gen)
                new_labels.append(torch.full((num_gen,), l, dtype=torch.long).to(device))
                
    if new_feats:
        gen_feats = torch.cat(new_feats, dim=0)
        gen_labels = torch.cat(new_labels, dim=0)
        
        return torch.cat([features, gen_feats], dim=0), torch.cat([labels, gen_labels], dim=0)
        
    return features, labels

def get_train_valid_sampler(trainset, valid=0.1):
    size = len(trainset)
    idx = list(range(size))
    split = int(valid*size)
    return SubsetRandomSampler(idx[split:]), SubsetRandomSampler(idx[:split])

def get_MELD_loaders(path, embed_path=None, batch_size=32, valid=0.1, classify='emotion', num_workers=0, pin_memory=False, imbalance_ratio=1.0, dialogue_level=False):
    
    # Use the Aligned/Dialogue datasets if we are targeting a directory (processed features) or if embed_path is provided
    # Heuristics: check keywords in path, or if path is a directory containing train.pkl
    is_processed = (
        'roberta_processed' in path or 
        (os.path.isdir(path) and os.path.exists(os.path.join(path, 'train.pkl')))
    )

    if embed_path or dialogue_level or is_processed:
        embedding_matrix = None
        if embed_path:
            print(f"Using Embed Path: {embed_path}")
            print(f"Pre-loading embedding matrix from {embed_path}...")
            with open(embed_path, 'rb') as f:
                embedding_matrix = torch.FloatTensor(pickle.load(f))

        DatasetClass = DialogueMELDDataset if dialogue_level else AlignedMELDDataset
        print(f"Dataset Class: {DatasetClass.__name__}")
        
        # Note: MELD 'dev' is used as validation.
        trainset = DatasetClass(path, embedding_matrix, split='train')
        
        # Apply Sampling Mask if IR > 1.0
        if hasattr(trainset, 'apply_sampling_mask'):
             trainset.apply_sampling_mask(imbalance_ratio)
        
        validset = DatasetClass(path, embedding_matrix, split='dev')
        testset  = DatasetClass(path, embedding_matrix, split='test')
        
        train_loader = DataLoader(trainset,
                                  batch_size=batch_size,
                                  shuffle=True,
                                  collate_fn=trainset.collate_fn,
                                  num_workers=num_workers,
                                  pin_memory=pin_memory)
        valid_loader = DataLoader(validset,
                                  batch_size=batch_size,
                                  shuffle=False,
                                  collate_fn=validset.collate_fn,
                                  num_workers=num_workers,
                                  pin_memory=pin_memory)  
        test_loader = DataLoader(testset,
                                 batch_size=batch_size,
                                 shuffle=False,
                                 collate_fn=testset.collate_fn,
                                 num_workers=num_workers,
                                 pin_memory=pin_memory)
        return train_loader, valid_loader, test_loader

    # Original loader (Only supports Utterance Level)
    print(f"Using Original MELDDataset (Utterance Level) from {path}")
    trainset = MELDDataset(path, classify)
    testset = MELDDataset(path, classify, train=False)
    
    train_sampler, valid_sampler = get_train_valid_sampler(trainset, valid)
    train_loader = DataLoader(trainset,
                              batch_size=batch_size,
                              sampler=train_sampler,
                              collate_fn=trainset.collate_fn,
                              num_workers=num_workers,
                              pin_memory=pin_memory)
    valid_loader = DataLoader(trainset,
                              batch_size=batch_size,
                              sampler=valid_sampler,
                              collate_fn=trainset.collate_fn,
                              num_workers=num_workers,
                              pin_memory=pin_memory)  
    test_loader = DataLoader(testset,
                             batch_size=batch_size,
                             collate_fn=testset.collate_fn,
                             num_workers=num_workers,
                             pin_memory=pin_memory)

    return train_loader, valid_loader, test_loader

def train_or_eval_model(model, loss_function, dataloader, epoch, optimizer=None, train=False, tau=1.0, gen_alpha=1.0):
    losses = []
    preds = []
    labels = []
    masks = []
    alphas, alphas_f, alphas_b, vids = [], [], [], []
    assert not train or optimizer!=None
    if train:
        model.train()
    else:
        model.eval()
        
    for batch_index, data in enumerate(dataloader):
        if train:
            optimizer.zero_grad()
        
        # Determine Data Format
        is_dialogue_level = (len(data) == 5)
        
        if len(data) == 4 or len(data) == 5:
            # Aligned / Dialogue Format
            if is_dialogue_level:
                # feat, label, seq_len, mask, id
                features, label, _, umask, _ = data
            else:
                # feat, label, umask, id
                features, label, umask, _ = data

            if cuda: 
                features = features.cuda()
                label = label.cuda()
                umask = umask.cuda()
            
            # --- DEBUG: Print feature stats for the first batch of epoch 0 ---
            if epoch == 0 and len(losses) == 0:
                print(f"DEBUG: Feature Mean={features.mean().item():.4f}, Std={features.std().item():.4f}, Max={features.max().item():.4f}, Min={features.min().item():.4f}")
            
            # Forward
            # features: (Seq, Batch, D)
            log_prob, alpha, alpha_f, alpha_b, hidden = model(features, None, umask)
            # log_prob: (Seq, Batch, C)
            # hidden: (Seq, Batch, D_h)
            
            # Prepare for Loss
            # --- Feature Generation (Ours) ---
            generated = False
            seq_len = features.size(0)
            
            if train and args.use_gen and epoch >= args.warmup_gen:
                # 1. Extract Valid Hidden States
                hidden_perm = hidden.permute(1, 0, 2).contiguous()
                features_flat = hidden_perm.view(-1, hidden.size(2)) # (Batch*Seq, D)
                
                if is_dialogue_level:
                    # Label is already (Batch, Seq)
                    labels_flat = label.view(-1)
                else:
                    # Label is (Batch), expand to (Batch, Seq)
                    label_exp = label.unsqueeze(1).repeat(1, seq_len)
                    labels_flat = label_exp.view(-1)
                
                mask_flat = umask.view(-1)
                valid_idx = mask_flat.bool()
                
                valid_feat = features_flat[valid_idx]
                valid_lbl = labels_flat[valid_idx]
                
                # 2. Generate
                record_budget(args, epoch + 1, batch_index, valid_lbl, data[-1])
                if args.augmentation == 'weight_only':
                    aug_feat, aug_lbl = valid_feat, valid_lbl
                else:
                    aug_feat, aug_lbl = generate_features_simple(model, valid_feat, valid_lbl, features.device, tau=tau, alpha=gen_alpha)
                
                # 3. Re-Classify
                aug_logits = model.smax_fc(aug_feat)
                lp_ = F.log_softmax(aug_logits, dim=1)
                
                labels_ = aug_lbl
                masks_ = torch.ones_like(labels_).float()
                generated = True
            
            if not generated:
                # Standard Logic
                if is_dialogue_level:
                    # Dialogue Level: Labels are (Batch, Seq)
                    lp_ = log_prob.permute(1, 0, 2).contiguous().view(-1, log_prob.size(2)) # (Batch*Seq, C)
                    labels_ = label.view(-1) # (Batch*Seq)
                    masks_ = umask.view(-1) # (Batch*Seq)
                else:
                    # Utterance Level: Labels are (Batch), expand
                    label_exp = label.unsqueeze(1).repeat(1, seq_len)
                    lp_ = log_prob.transpose(0, 1).contiguous().view(-1, log_prob.size()[2])
                    labels_ = label_exp.view(-1)
                    masks_ = umask.view(-1)
            
            # Safe Labels for Loss (Handle -1)
            labels_safe = labels_.clone()
            labels_safe[labels_safe == -1] = 0
            
            # Compute Loss
            loss = loss_function(lp_, labels_safe, masks_)
            if train and args.use_gen and epoch >= args.warmup_gen and args.augmentation == 'weight_only':
                loss = weight_only_loss(model.smax_fc, lp_, valid_feat, valid_lbl, loss_function.weight, tau)
            
            # Collect predictions
            pred_ = torch.argmax(lp_, 1) 
            
            # Collect valid stats
            valid_mask_bool = masks_.bool()
            
            if valid_mask_bool.sum() > 0:
                preds.append(pred_[valid_mask_bool].data.cpu().numpy())
                labels.append(labels_[valid_mask_bool].data.cpu().numpy())
                masks.append(masks_[valid_mask_bool].cpu().numpy())
            
        else:
            # Old Format (MELDDataset) - Not updated for Gen/Dialogue
            textf, acouf, qmask, umask, label \
                    = [d.cuda() for d in data[:-1]] if cuda else data[:-1]
            
            log_prob, alpha, alpha_f, alpha_b, hidden = model(textf, qmask, umask) 
            lp_ = log_prob.transpose(0, 1).contiguous().view(-1, log_prob.size()[2])
            labels_ = label.view(-1)
            loss = loss_function(lp_, labels_, umask)

            pred_ = torch.argmax(lp_, 1)
            preds.append(pred_.data.cpu().numpy())
            labels.append(labels_.data.cpu().numpy())
            masks.append(umask.view(-1).cpu().numpy())
            vids += data[-1]

        losses.append(loss.item()*masks[-1].sum())
        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            if args.tensorboard:
                for param in model.named_parameters():
                    writer.add_histogram(param[0], param[1].grad, epoch)
            optimizer.step()
            
        else:
            alphas += alpha
            alphas_f += alpha_f
            alphas_b += alpha_b
            # vids handled above

    if preds!=[]:
        preds  = np.concatenate(preds)
        labels = np.concatenate(labels)
        masks  = np.concatenate(masks)
    else:
        return float('nan'), float('nan'), [], [], [], float('nan'), []

    avg_loss = round(np.sum(losses)/np.sum(masks), 4)
    avg_accuracy = round(accuracy_score(labels, preds)*100, 2)
    avg_fscore = round(f1_score(labels, preds, average='weighted')*100, 2)
    
    return avg_loss, avg_accuracy, labels, preds, masks, avg_fscore, [alphas, alphas_f, alphas_b, vids]

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--no-cuda', action='store_true', default=False, help='does not use GPU')
    parser.add_argument('--lr', type=float, default=0.0001, metavar='LR', help='learning rate')
    parser.add_argument('--l2', type=float, default=0.00001, metavar='L2', help='L2 regularization weight')
    parser.add_argument('--dropout', type=float, default=0.25, metavar='dropout', help='dropout rate')
    parser.add_argument('--batch-size', type=int, default=64, metavar='BS', help='batch size')
    parser.add_argument('--epochs', type=int, default=60, metavar='E', help='number of epochs')
    parser.add_argument('--attention', action='store_true', default=False, help='use attention on top of lstm')
    parser.add_argument('--tensorboard', action='store_true', default=False, help='Enables tensorboard log')
    parser.add_argument('--classify', default='emotion', help='classify emotion or sentiment')
    parser.add_argument('--path', default='./MELD_features', help='path to features')
    parser.add_argument('--embed_path', default=None, help='path to embedding.p for AlignedMELDDataset')
    parser.add_argument('--use_gaussian', action='store_true', default=False, help='use gaussian prototype head')
    
    # --- Ablation Arguments ---
    parser.add_argument('--use_gen', action='store_true', default=False, help='use feature generation augmentation')
    parser.add_argument('--warmup_gen', type=int, default=40, help='warmup epochs before starting generation')
    parser.add_argument('--deceive_scale', action='store_true', default=False, help='use target mean counts for Gaussian scale')
    parser.add_argument('--balance_weight', action='store_true', default=False, help='use target mean counts for Loss weight')
    parser.add_argument('--imbalance_ratio', type=float, default=1.0, help='imbalance ratio (1.0 = full data)')
    parser.add_argument('--save_name', default='best_model_MELD.pt', help='filename to save the best model')
    parser.add_argument('--dialogue_level', action='store_true', default=False, help='Model dialogue context (True) or utterance context (False)')
    # --------------------------
    
    parser.add_argument('--radius_strategy', default='inverse', choices=['inverse', 'fixed'], help='radius strategy for gaussian head: inverse (scale based on count) or fixed')
    parser.add_argument('--scale_factor', type=float, default=1.0, help='scaling factor (lambda) for inverse strategy')
    parser.add_argument('--tau', type=float, default=1.0, help='Temperature tau for Power Law Smoothing (0 to 1)')
    parser.add_argument('--alpha', type=float, default=1.0, help='Scaling factor alpha for feature generation')
    parser.add_argument('--seed', type=int, default=42, metavar='SEED', help='random seed')
    parser.add_argument('--num_workers', type=int, default=4, help='number of workers for dataloader')
    parser.add_argument('--pin_memory', action='store_true', default=True, help='pin memory for dataloader')
    parser.add_argument('--augmentation', choices=['prototype','oversample','jitter','weight_only'], default='prototype')
    args = parser.parse_args()

    # Set seed before anything else
    set_seed(args.seed)

    print(args)

    args.cuda = torch.cuda.is_available() and not args.no_cuda
    if args.cuda:
        print('Running on GPU')
    else:
        print('Running on CPU')
    
    # Make cuda available to functions if needed (using global 'cuda')
    cuda = args.cuda

    if args.tensorboard:
        from tensorboardX import SummaryWriter
        writer = SummaryWriter()

    batch_size = args.batch_size
    n_epochs   = args.epochs
    
    if args.classify == 'emotion':
        n_classes  = 7
    elif args.classify == 'sentiment':
        n_classes  = 3

    D_e = 100
    D_h = 100

    train_loader, valid_loader, test_loader = get_MELD_loaders(args.path, 
                                                               embed_path=args.embed_path,
                                                               batch_size=batch_size,
                                                               valid=0.0,
                                                               classify=args.classify,
                                                               num_workers=args.num_workers,
                                                               pin_memory=args.pin_memory,
                                                               imbalance_ratio=args.imbalance_ratio,
                                                               dialogue_level=args.dialogue_level)

    # Determine D_m from data
    print("Determining input dimension D_m...")
    first_batch = next(iter(train_loader))
    if len(first_batch) >= 4:
         D_m = first_batch[0].size(2)
         print(f"Detected Feature Dimension D_m: {D_m}")
    else:
         # Old Dataset
         D_m = first_batch[0].size(2)
         print(f"Detected Original Dataset. D_m = {D_m}")

    print("Computing class counts...")
    class_counts = torch.zeros(n_classes)
    for data in train_loader:
        if len(data) >= 4:
                # feat, label, [len], umask, [id]
                # If dialogue: len=5, label=(Batch, Seq)
                # If aligned: len=4, label=(Batch)
                
                is_dia = (len(data) == 5)
                
                if is_dia:
                    # umask is (Batch, Seq)
                    # label is (Batch, Seq)
                    _, label, _, umask, _ = data
                    mask_flat = umask.view(-1)
                    label_flat = label.view(-1)
                    valid_labels = label_flat[mask_flat == 1]
                else:
                    _, label, umask, _ = data
                    seq_len = umask.size(1)
                    label_exp = label.unsqueeze(1).repeat(1, seq_len)
                    valid_labels = label_exp[umask == 1]
        else:
                umask = data[3].view(-1)
                label = data[4].view(-1)
                valid_labels = label[umask == 1]
        
        counts = torch.bincount(valid_labels.cpu(), minlength=n_classes)
        class_counts += counts.float()

    print(f"Class counts (Active): {class_counts}")
    if args.cuda:
        class_counts = class_counts.cuda()

    # Weights (Original Raw)
    weights = 1.0 / (class_counts + 1.0)
    weights = weights / weights.sum() * n_classes
    if args.cuda:
        weights = weights.cuda()
    
    print(f"Class Weights (Original Raw): {weights}")

    # --- Strategy Configuration (Consistent with IEMOCAP) ---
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
    
    model = LSTMModel(D_m, D_e, D_h,
                      n_classes=n_classes,
                      dropout=args.dropout,
                      attention=args.attention,
                      use_gaussian=args.use_gaussian,
                      radius_strategy=args.radius_strategy,
                      class_counts=model_counts,
                      scale_factor=args.scale_factor)
    if cuda:
        model.cuda()
        
    # 2. Pass weights to Loss
    loss_function = MaskedNLLLoss(weight=loss_weights)
    optimizer = optim.Adam(model.parameters(),
                           lr=args.lr,
                           weight_decay=args.l2)

    best_fscore, best_loss, best_label, best_pred, best_mask = None, None, None, None, None
    best_val_fscore = 0.0 # Start at 0
    all_peak_mems = []
    all_times = []


    prepare_run(globals(), 'meld')

    for e in range(n_epochs):
        if args.cuda:
            torch.cuda.reset_peak_memory_stats()
        start_time = time.time()
        train_loss, train_acc, _, _, _, train_fscore, _ = train_or_eval_model(model, loss_function,
                                               train_loader, e, optimizer, True, tau=args.tau, gen_alpha=args.alpha)
        valid_loss, valid_acc, val_label, val_pred, _, val_fscore, _ = train_or_eval_model(model, loss_function, valid_loader, e, tau=args.tau, gen_alpha=args.alpha)
        test_loss, test_acc, test_label, test_pred, test_mask, test_fscore, attentions = train_or_eval_model(model, loss_function, test_loader, e, tau=args.tau, gen_alpha=args.alpha)

        if val_fscore > best_val_fscore:
            best_val_fscore = val_fscore
            best_fscore, best_loss, best_label, best_pred, best_mask, best_attn =\
                test_fscore, test_loss, test_label, test_pred, test_mask, attentions
            
            # Save Best Model
            torch.save(model.state_dict(), args.save_name)
            print(f"  >> Saved Best Model to {args.save_name} (Val F1: {best_val_fscore:.2f})")

        record_epoch(globals())
        elapsed = time.time()-start_time
        all_times.append(elapsed)
        peak_mem = torch.cuda.max_memory_allocated() / 1024**2 if args.cuda else 0
        all_peak_mems.append(peak_mem)

        if args.tensorboard:
            writer.add_scalar('test: accuracy/loss', test_acc/test_loss, e)
            writer.add_scalar('train: accuracy/loss', train_acc/train_loss, e)
        print('epoch {} train_loss {} train_acc {} train_fscore {} valid_loss {} valid_acc {} val_fscore {} test_loss {} test_acc {} test_fscore {} Peak Mem {}MB time {}'.\
                format(e+1, train_loss, train_acc, train_fscore, valid_loss, valid_acc, val_fscore,
                        test_loss, test_acc, test_fscore, round(peak_mem, 2), round(elapsed, 2)))
    if args.tensorboard:
        writer.close()

    print('Test performance..')
    print('Loss {} F1-score {}'.format(best_loss,
                                     round(f1_score(best_label, best_pred, sample_weight=best_mask, average='weighted')*100, 2)))
    print('Average Peak Mem: {:.2f}MB | Average Epoch Time: {:.2f}s'.format(np.mean(all_peak_mems), np.mean(all_times)))
    
    if args.classify == 'emotion':
        target_names = ['Neutral', 'Surprise', 'Fear', 'Sadness', 'Joy', 'Disgust', 'Anger']
        print(classification_report(best_label, best_pred, sample_weight=best_mask, digits=4, target_names=target_names))
    else:
        print(classification_report(best_label, best_pred, sample_weight=best_mask, digits=4))
        
    print(confusion_matrix(best_label, best_pred, sample_weight=best_mask))


    finish_run(globals())
