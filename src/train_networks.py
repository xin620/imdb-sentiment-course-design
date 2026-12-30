"""Execute the shared-seeder network screening in a separate, checkpointed process."""
from __future__ import annotations
import argparse
import time
from itertools import product
from src.common import config, METRICS, MODELS
from src.network import load_seqs, train
from src.cli import select_model, final

parser = argparse.ArgumentParser()
parser.add_argument('--part', choices=['cnn', 'lstm', 'final'], required=True)
args = parser.parse_args()
cfg = config()
tr, ytr = load_seqs('train')
va, yva = load_seqs('val')
sc = cfg['shared_screen']
if args.part != 'final':
    kind = args.part
    for fmode in ['random', 'w2v']:
        for g in cfg['screen_grid'][kind]:
            for sd in ([cfg['seed']] if fmode == 'random' else [cfg['seed'], cfg['seed'] + 1]):
                name = f'screen_{kind}_{fmode}_e{g["embed_dim"]}_lr{g["lr"]}_s{sd}'
                p = {**g, 'type': kind, 'max_length': sc['max_length'], 'batch_size': sc['batch_size'], 'maximum_epochs':sc['epochs']}
                print('START', name, time.strftime('%H:%M:%S'), flush=True)
                train(p, tr, ytr, va, yva, exp_id=name, seed=sd, freeze=fmode == 'w2v', basis='w2v_clean.npz' if fmode == 'w2v' else None,
                      epochs=sc['epochs'], patience=sc['patience'], min_epochs=sc['min_epochs'], batch_size=sc['batch_size'],
                      lr=g['lr'], weight_decay=sc['weight_decay'], dirname='screen', once=False, kind=kind)
    select_model()
else:
    if not (MODELS / 'final' / 'cnn.pt').exists() or not (MODELS / 'final' / 'lstm.pt').exists():
        pass
    if not (METRICS / 'final' / 'selected_receipt.json').exists():
        final()
