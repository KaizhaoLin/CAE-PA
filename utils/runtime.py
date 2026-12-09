"""RNG-neutral experiment recording and checkpoint evaluation."""
import hashlib
import inspect
import json
import os
import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, confusion_matrix


def state_hash(state):
    h = hashlib.sha256()
    for name, value in state.items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rng_hash():
    import random
    states = {'python': pickle.dumps(random.getstate()),
              'numpy': pickle.dumps(np.random.get_state()),
              'torch': torch.get_rng_state().numpy().tobytes()}
    if torch.cuda.is_available():
        states.update({f'cuda{i}': v.cpu().numpy().tobytes()
                       for i, v in enumerate(torch.cuda.get_rng_state_all())})
    return {k: hashlib.sha256(v).hexdigest() for k, v in states.items()}


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def metrics(labels, predictions, dataset):
    n = 4 if dataset == 'iemocap' else 7
    scores = f1_score(labels, predictions, labels=list(range(n)), average=None, zero_division=0) * 100
    tail = [1] if n == 4 else [2, 3, 5]
    return {'macro_f1': float(scores.mean()),
            'weighted_f1': float(f1_score(labels, predictions, average='weighted', zero_division=0) * 100),
            'tail_f1': float(scores[tail].mean()), 'per_class_f1': scores.tolist(),
            'confusion_matrix': confusion_matrix(labels, predictions, labels=list(range(n))).tolist(),
            'n': len(labels)}


def prepare_run(scope, dataset):
    args, model = scope['args'], scope['model']
    out = Path(args.save_name).resolve().parent
    out.mkdir(parents=True, exist_ok=True)
    scope['_release_out'], scope['_release_dataset'] = out, dataset
    scope['_release_best'] = 0.0
    scope['_release_selected'] = None
    model._pa_generated_counts = [0] * (4 if dataset == 'iemocap' else 7)
    before = rng_hash()
    write(out/'config.json', {'args': vars(args), 'dataset': dataset,
          'initial_state_sha256': state_hash(model.state_dict()), 'rng': before,
          'selection': 'strict validation W-F1 improvement rounded to two decimals; earliest tie'})
    assert before == rng_hash()
    checkpoint = os.environ.get('CAE_PA_EVALUATE')
    if checkpoint:
        device = next(model.parameters()).device
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        evaluate = scope['train_or_eval_model']
        extra = {'phase': 'test'} if 'phase' in inspect.signature(evaluate).parameters else {}
        with torch.no_grad():
            result = evaluate(model, scope['loss_function'], scope['test_loader'], 0,
                              tau=args.tau, gen_alpha=args.alpha, **extra)
        labels, predictions = result[2], result[3]
        write(out/'evaluation.json', metrics(labels, predictions, dataset))
        np.savez_compressed(out/'predictions.npz', labels=labels, predictions=predictions)
        raise SystemExit(0)


def record_epoch(scope):
    before = rng_hash()
    out, ds = scope['_release_out'], scope['_release_dataset']
    model = scope['model']
    row = {'epoch': scope['e']+1, 'train_loss': float(scope['train_loss']),
           'train_weighted_f1': float(scope['train_fscore']),
           'val': metrics(scope['val_label'], scope['val_pred'], ds),
           'test': metrics(scope['test_label'], scope['test_pred'], ds),
           'val_loss': float(scope['valid_loss']), 'test_loss': float(scope['test_loss']),
           'state_sha256': state_hash(model.state_dict()), 'rng': before}
    with (out/'metrics.jsonl').open('a') as f:
        f.write(json.dumps(row, allow_nan=False)+'\n')
    adapter = getattr(model, '_fasa_adapter', None)
    if adapter:
        adapter.record()
    if scope['val_fscore'] > scope['_release_best']:
        scope['_release_best'] = scope['val_fscore']
        scope['_release_selected'] = row
        np.savez_compressed(out/'predictions.npz', labels=scope['test_label'], predictions=scope['test_pred'])
        if adapter:
            torch.save(adapter.state(),out/'best_fasa_state.pt')
    if os.environ.get('CAE_PA_SAVE_LAST') == '1':
        torch.save(model.state_dict(), out/'last.pt')
    assert before == rng_hash(), 'Recording changed the random stream'


def finish_run(scope):
    write(scope['_release_out']/'results.json', {'selected': scope['_release_selected'],
          'epochs': scope['args'].epochs, 'dataset': scope['_release_dataset']})
