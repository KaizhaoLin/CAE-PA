"""MELD long-tail losses using the paper's original comparison training loop."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from datasets.bclstm_meld import AlignedMELDDataset
from models.bclstm import LSTMModel
from experiments.losses import MaskedLogitAdjustment, MaskedBalancedSoftmax, MaskedCBLoss, MaskedFocalLoss
from utils.randomness import set_seed
from utils.runtime import metrics, rng_hash, state_hash, write


def train_or_eval_model(model, criterion, dataloader, optimizer=None, train=False, device='cuda'):
    if train: model.train()
    else: model.eval()
    all_losses, all_preds, all_labels = [], [], []
    
    for data in dataloader:
        if train: optimizer.zero_grad()
        features, labels, umask, _ = [d.to(device) if torch.is_tensor(d) else d for d in data]
        log_prob, _, _, _, hidden = model(features, None, umask)
        hidden_bf = hidden.permute(1, 0, 2).contiguous() 
        logits_bf = model.smax_fc(hidden_bf) 
        
        loss = criterion(logits_bf, labels, umask)

        if train:
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0); optimizer.step()
        
        all_losses.append(loss.item())
        preds = torch.argmax(logits_bf, dim=-1).cpu().numpy()
        labels_np = labels.cpu().numpy(); umask_np = umask.cpu().numpy()
        if labels_np.ndim == 1:
            for i in range(len(labels_np)):
                if umask_np[i][0] == 1: all_preds.append(preds[i][0]); all_labels.append(labels_np[i])
        else:
            for i in range(len(labels_np)):
                for j in range(len(labels_np[i])):
                    if umask_np[i][j] == 1: all_preds.append(preds[i][j]); all_labels.append(labels_np[i][j])
                    
    total = len(all_labels)
    acc = accuracy_score(all_labels, all_preds) if total > 0 else 0
    f1_w = f1_score(all_labels, all_preds, average='weighted') if total > 0 else 0
    f1_m = f1_score(all_labels, all_preds, average='macro') if total > 0 else 0
    per_class_f1 = f1_score(all_labels, all_preds, average=None) if total > 0 else [0.0]*7
    return np.mean(all_losses), acc, f1_w, f1_m, per_class_f1, np.asarray(all_labels), np.asarray(all_preds)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--control_loss', required=True, choices=['LA', 'BSCE', 'CB-Focal', 'Focal'])
    parser.add_argument('--path', required=True)
    parser.add_argument('--save_name', required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch-size', dest='batch_size', type=int, default=128)
    parser.add_argument('--l2', type=float, default=1e-5)
    parser.add_argument('--dropout', type=float, default=0.25)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--no-cuda', action='store_true')
    parser.add_argument('--imbalance_ratio', type=float, default=1.0)
    parser.add_argument('--scale_factor', type=float, default=0.5)
    args = parser.parse_args()
    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu'

    train_dataset = AlignedMELDDataset(args.path, split='train')
    valid_dataset = AlignedMELDDataset(args.path, split='dev')
    test_dataset = AlignedMELDDataset(args.path, split='test')
    if args.imbalance_ratio > 1.0:
        train_dataset.apply_sampling_mask(args.imbalance_ratio)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, collate_fn=train_dataset.collate_fn, shuffle=True, num_workers=args.num_workers)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, collate_fn=valid_dataset.collate_fn, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, collate_fn=test_dataset.collate_fn, num_workers=args.num_workers)
    all_train_labels = [train_dataset.data_dict[key]['label'] for key in train_dataset.keys]
    counts = torch.tensor([all_train_labels.count(i) for i in range(7)]).float()
    print(f'Class Counts: {counts}')

    # Preserve the original reseeding and sample-batch draw before initialization.
    set_seed(args.seed)
    sample_batch = next(iter(train_loader))
    D_m = sample_batch[0].size(2)
    model = LSTMModel(D_m, 100, 100, 7, dropout=args.dropout, attention=True,
                      use_gaussian=False, class_counts=counts,
                      radius_strategy='inverse', scale_factor=args.scale_factor).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2)
    if args.control_loss == 'LA':
        criterion = MaskedLogitAdjustment(counts.tolist(), tau=1.0)
    elif args.control_loss == 'BSCE':
        criterion = MaskedBalancedSoftmax(counts.tolist(), scale=1.0)
    elif args.control_loss == 'CB-Focal':
        criterion = MaskedCBLoss(counts.tolist(), beta=0.9999, gamma=2.0)
    else:
        criterion = MaskedFocalLoss(counts.tolist(), gamma=2.0)

    out = Path(args.save_name).resolve().parent
    out.mkdir(parents=True, exist_ok=True)
    before = rng_hash()
    write(out/'config.json', {'args': vars(args), 'dataset': 'meld',
          'initial_state_sha256': state_hash(model.state_dict()), 'rng': before,
          'selection': 'strict validation W-F1 improvement without rounding; earliest tie'})
    assert before == rng_hash()
    checkpoint = os.environ.get('CAE_PA_EVALUATE')
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        result = train_or_eval_model(model, criterion, test_loader, device=device)
        write(out/'evaluation.json', metrics(result[5], result[6], 'meld'))
        np.savez_compressed(out/'predictions.npz', labels=result[5], predictions=result[6])
        return

    best_val_f1_w = 0.0
    selected = None
    for epoch in range(args.epochs):
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        start_time = time.time()
        train_result = train_or_eval_model(model, criterion, train_loader, optimizer, True, device)
        valid_result = train_or_eval_model(model, criterion, valid_loader, device=device)
        test_result = train_or_eval_model(model, criterion, test_loader, device=device)
        # Recording preserves the random stream used by the next epoch.
        before = rng_hash()
        row = {'epoch': epoch+1, 'train_loss': float(train_result[0]),
               'train_weighted_f1': float(train_result[2]*100),
               'val_loss': float(valid_result[0]), 'test_loss': float(test_result[0]),
               'val': metrics(valid_result[5], valid_result[6], 'meld'),
               'test': metrics(test_result[5], test_result[6], 'meld'),
               'state_sha256': state_hash(model.state_dict()), 'rng': before}
        with (out/'metrics.jsonl').open('a') as f:
            f.write(json.dumps(row, allow_nan=False)+'\n')
        if valid_result[2] > best_val_f1_w:
            best_val_f1_w = valid_result[2]
            selected = row
            torch.save(model.state_dict(), args.save_name)
            np.savez_compressed(out/'predictions.npz', labels=test_result[5], predictions=test_result[6])
        if os.environ.get('CAE_PA_SAVE_LAST') == '1':
            torch.save(model.state_dict(), out/'last.pt')
        assert before == rng_hash(), 'Recording changed the random stream'
        print(f'Epoch {epoch+1:03d} | Val W-F1: {valid_result[2]:.4f} | Test W-F1: {test_result[2]:.4f} | Time: {time.time()-start_time:.2f}s', flush=True)
    write(out/'results.json', {'selected': selected, 'epochs': args.epochs, 'dataset': 'meld'})
    print(json.dumps(selected['test'], indent=2))


if __name__ == '__main__':
    main()
