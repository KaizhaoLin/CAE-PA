"""Run a saved experiment, writing each invocation to a fresh output directory."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
import json
import os
from pathlib import Path
import runpy
import sys
import traceback

ROOT = Path(__file__).resolve().parent


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.console.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        self.log.flush()

    def isatty(self):
        return False


def experiment_name(cfg, args, opts):
    family = cfg['driver'].split('_')[0]
    backbone = family if family in ('bclstm', 'dialoguernn', 'mmgcn') else 'bclstm'
    loss = args.get('control_loss', 'original')
    if family == 'fasa':
        method = 'fasa_weight'+str(cfg['environment']['FASA_AUG_WEIGHT'])
    elif loss != 'original':
        method = {'LA':'logit_adjustment','BSCE':'balanced_softmax','CB-Focal':'cb_focal','Focal':'class_weighted_focal'}[loss]
    elif family == 'controls' and args.get('augmentation') != 'prototype':
        method = 'cae_'+{'oversample':'oversampling','jitter':'jitter','weight_only':'weight_only'}[args['augmentation']]
    elif family == 'mmgcn':
        method = {'full':'caepa','cae':'cae_only','fixed':'fixed','linear':'linear'}[args['method']]
    elif not args.get('use_gaussian'):
        method = 'linear'
    elif args.get('augmentation') in ('oversample','jitter'):
        method = 'cae_'+{'oversample':'oversampling','jitter':'jitter'}[args['augmentation']]
    elif args['radius_strategy'] == 'fixed':
        method = 'pa_only' if args.get('use_gen') else 'fixed'
    elif cfg['args'].get('deceive_scale') and cfg['args'].get('tau') == 1:
        # Name the saved experiment; CLI overrides are appended below.
        # At tau=1, PA needs a separate quota exponent below 1.
        pa_enabled = cfg['args'].get('use_gen') and cfg['args'].get('tau_pa', 1) < 1
        method = 'raw_pa' if pa_enabled else 'raw_expansion'
    elif args.get('deceive_scale'):
        method = 'caepa' if args.get('use_gen') else 'cae_only'
    else:
        method = 'raw_pa' if args.get('use_gen') else 'raw_expansion'
    parts = [backbone, method]
    if cfg['dataset'] == 'iemocap':
        ir = args['imbalance_ratio']
        parts.append('natural' if float(ir)==1 else f'ir{float(ir):g}')
    for key in ('tau','alpha','scale_factor'):
        if getattr(opts,key) is not None:
            parts.append(f'{key}{args[key]:g}')
    parts.append('seed'+str(args['seed']))
    return '_'.join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output', type=Path, help='New directory; defaults to outputs/DATASET/experiment_timestamp')
    parser.add_argument('--metadata', type=Path)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--evaluate', type=Path)
    parser.add_argument('--warmup', type=int)
    parser.add_argument('--tau', type=float)
    parser.add_argument('--alpha', type=float)
    parser.add_argument('--scale-factor', type=float)
    parser.add_argument('--ir', type=float, choices=(10, 50, 100), help='Override the IEMOCAP imbalance ratio')
    parser.add_argument('--fasa-weight', type=float, choices=(0.03, 0.1, 0.3), help='Override the FASA augmentation-loss coefficient')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--dry-run', action='store_true')
    opts = parser.parse_args()
    cfg = json.loads(opts.config.read_text())
    args = dict(cfg['args'])
    if opts.ir is not None:
        if cfg['dataset'] != 'iemocap':
            parser.error('--ir applies only to IEMOCAP.')
        if args['imbalance_ratio'] != opts.ir:
            args['imbalance_ratio'] = opts.ir
    if opts.fasa_weight is not None:
        if cfg['driver'] != 'fasa_meld':
            parser.error('--fasa-weight applies only to FASA.')
        cfg['environment']['FASA_AUG_WEIGHT'] = f'{opts.fasa_weight:g}'
    for key in ('seed','epochs','tau','alpha','scale_factor'):
        if getattr(opts,key) is not None:
            args[key] = getattr(opts,key)
    graph = cfg['driver']=='mmgcn_meld'
    if opts.warmup is not None:
        args['warmup' if graph else 'warmup_gen'] = opts.warmup
    stem = experiment_name(cfg,args,opts)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out = (opts.output or ROOT/'outputs'/cfg['dataset'].upper()/(stem+'_'+stamp)).resolve()
    archive = (ROOT/'logs').resolve()
    if out==archive or archive in out.parents:
        parser.error('logs/ is reserved for archived results; use outputs/ for new runs.')
    if out.exists():
        parser.error('Output directory already exists; choose a new directory.')
    for key,value in cfg.get('environment',{}).items():
        os.environ[key] = str(value)
    if graph:
        os.environ['CAE_PA_MELD'] = str(opts.data_root.resolve()/'MELD_features')
        if opts.metadata:
            os.environ['CAE_PA_METADATA'] = str(opts.metadata.resolve())
        args['output'] = str(out)
        if opts.evaluate:
            args['evaluate'] = str(opts.evaluate.resolve())
    else:
        args['path'] = str(opts.data_root.resolve()/('IEMOCAP_features/IEMOCAP_features_raw.pkl' if cfg['dataset']=='iemocap' else 'MELD_features'))
        args['save_name'] = str(out/'best.pt')
        if opts.evaluate:
            os.environ['CAE_PA_EVALUATE'] = str(opts.evaluate.resolve())
        else:
            os.environ.pop('CAE_PA_EVALUATE',None)
    argv = []
    for key,value in args.items():
        if value is None or value is False:
            continue
        flag = key.replace('_','-') if graph else {'batch_size':'batch-size','no_cuda':'no-cuda'}.get(key,key)
        argv.append('--'+flag)
        if value is not True:
            argv.append(str(value))
    invocation = {'configuration':str(opts.config.resolve()),'experiment':stem,'output':str(out),'config':cfg,'argv':argv}
    if opts.dry_run:
        print(json.dumps(invocation,indent=2))
        return
    out.mkdir(parents=True,exist_ok=False)
    (out/'invocation.json').write_text(json.dumps(invocation,indent=2)+'\n')
    with (out/'train.log').open('x') as log:
        with redirect_stdout(Tee(sys.stdout,log)),redirect_stderr(Tee(sys.stderr,log)):
            print('Output:',out,flush=True)
            import torch
            torch.set_num_threads(opts.threads)
            sys.argv = [cfg['driver']]+argv
            try:
                runpy.run_module('training.'+cfg['driver'],run_name='__main__')
            except Exception:
                traceback.print_exc()
                raise


if __name__=='__main__':
    main()
