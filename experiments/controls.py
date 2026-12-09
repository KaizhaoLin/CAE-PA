import json
from pathlib import Path

import torch
import torch.nn.functional as F
from utils.runtime import rng_hash


def allocations(labels, classes, tau):
    counts = torch.bincount(labels.detach().cpu(), minlength=classes)
    maximum = int(counts.max())
    return torch.tensor([int(maximum * (int(n)/maximum)**tau - int(n)) if 0 < n < maximum else 0
                         for n in counts], dtype=torch.long)


def record_budget(args, epoch, batch, labels, keys):
    before = rng_hash()
    g = allocations(labels, 7, args.tau)
    record = {'epoch': epoch, 'batch': batch, 'keys': keys,
              'real_counts': torch.bincount(labels.detach().cpu(), minlength=7).tolist(),
              'effective_extra_counts': g.tolist(),
              'materialized_extra_counts': [0]*7 if args.augmentation == 'weight_only' else g.tolist(),
              'rng_before_augmentation': before}
    with (Path(args.save_name).parent/'batch_budget.jsonl').open('a') as f:
        f.write(json.dumps(record)+'\n')
    assert rng_hash() == before, 'Passive budget recording changed RNG'


def weight_only_loss(head, real_lp, real_features, labels, weights, tau):
    g = allocations(labels, head.num_classes, tau)
    extra_lp = F.log_softmax(head(real_features.detach()), dim=1)
    per = F.nll_loss(extra_lp, labels, reduction='none')
    terms = [int(n)*weights[c]*per[labels==c].mean() for c,n in enumerate(g.tolist()) if n]
    extra = torch.stack(terms).sum() if terms else extra_lp.sum()*0
    real = F.nll_loss(real_lp, labels, weight=weights, reduction='sum')
    denominator = weights[labels].sum() + (g.to(weights)*weights).sum() + 1e-8
    return (real+extra)/denominator
