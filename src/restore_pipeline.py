"""Controlled, validation-selected learning from fixed label-blind data.

Dense review arrays are loaded through src.w2v_build, and model architecture and
classification heads share src.models. The ordinary official IMDB test is read
only after the validation selection is saved.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from src.common import PROCESSED, METRICS, MODELS, TABLES, LOGS, seed_everything, save_json, append_jsonl, load_json
from src.models import make
from src.baseline import metric_summary

THREADS = int(os.environ.get('NLP_THREADS', '4'))
MASK = 0

def build_model(kind, params, matrix, seed):
    torch.manual_seed(seed)
    if matrix is None:
        matrix = torch.randn((30000, params['embed_dim']))
        matrix[0].zero_()
    m = make(kind, matrix.float(), **{k:v for k,v in params.items() if k not in {'max_length','embed_dim','batch_size','name'}})
    m.embedding.weight = nn.Parameter(matrix.float().clone())
    return m


def load_arrays(name):
    split = 'train_fit' if name == 'train' else name
    with np.load(PROCESSED / f'encoded_{split}.npz') as z:
        offs, values, labels = z['offsets'], z['values'], z['labels']
    # Encoded token indices are NumPy int32: contiguous [length, IDs, length, IDs, …].
    number = len(offs) - 1
    return [values[offs[i]+1:offs[i]+1+int(values[offs[i]])] for i in range(number)], labels.astype(np.int64)


def tensor_batch(batch, labels=None):
    lengths = torch.tensor([len(s) for s in batch], dtype=torch.long)
    wid = torch.zeros((len(batch), int(lengths.max())), dtype=torch.long)
    for i, row in enumerate(batch):
        wid[i, :len(row)] = torch.from_numpy(row).long()
    valid = wid.ne(MASK)
    if labels is not None: labels = torch.as_tensor(labels, dtype=torch.long)
    return wid, lengths, valid, labels


@torch.inference_mode()
def predict(kind, model, seq, bs=128, return_attention=False):
    model.eval()
    result = np.empty(len(seq), dtype=np.float32)
    weights = [None] * len(seq)
    order = np.argsort([len(s) for s in seq], kind='stable')
    for start in range(0, len(order), bs):
        ii = order[start:start+bs]; batch = [seq[i] for i in ii]
        wid, length, mask, _ = tensor_batch(batch)
        logits = model(wid, length, mask)
        result[ii] = torch.sigmoid(logits).numpy()
    return result


def validate_arrays(seq, labels, rows=None, seed=2026):
    assert len(seq) == len(labels)
    if rows is not None and len(seq) >= int(rows.max()) + 1:
        return [seq[i] for i in rows], labels[rows]
    return seq, labels


def balanced_loss(logits, labels):
    # Equal class weights are close to (but are NOT) the sole objective for macro-F1.
    # Per-example weights are normalized per batch to avoid making their scale depend on batching.
    p = torch.softmax(logits, -1)
    weight = torch.where(labels == 1, .5 / p[:,1].mean().clamp_min(1e-8), .5 / p[:,0].mean().clamp_min(1e-8))
    # Equal multiplier for positives and negatives minimizes negative within-class NLL, not equal-class mean negative log likelihood.
    # Thus do NOT describe it as equal-category CE. It directly uses the soft class-count objective.
    return -(weight * torch.log(p[torch.arange(len(labels)), labels].clamp_min(1e-10))).mean()


def standard_ce(logits, labels):
    return nn.functional.cross_entropy(logits, labels)


def fit(kind, tx, ty, vx, vy, model, name, *, size=4000, epochs=2, lr=.001, bs=32, patience=1, loss_mode='standard'):
    """Fit on train only, choose checkpoint by fixed validation macro-F1 and ROC-AUC."""
    torch.set_num_threads(THREADS)
    base = METRICS / f'sealed_{kind}_{name}'
    model_path = MODELS / base.name; model_path = model_path.with_suffix('.pt')
    ckpt = model_path
    record_path = base.with_suffix('.json')
    if record_path.exists() and ckpt.exists():
        return load_json(record_path)
    seed_everything(2026)
    tx, ty = [tx[i] for i in np.flatnonzero(ty==0)[:size//2]] + [tx[i] for i in np.flatnonzero(ty==1)[:size//2]], np.concatenate([np.zeros(size//2,dtype=np.int64),np.ones(size//2,dtype=np.int64)])
    order=np.random.default_rng(2026).permutation(len(tx)); tx=[tx[i] for i in order]; ty=ty[order]
    vx, vy = validate_arrays(vx, vy, np.arange(min(2048, len(vx))))
    model.train()
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    hist = []; best = None; stale = 0; best_key = None
    tic = time.perf_counter()
    for ep in range(epochs):
        t = time.perf_counter()
        model.train()
        gen = torch.Generator().manual_seed(2026+ep)
        perm = torch.randperm(len(tx), generator=gen)
        losses = []; correct = total = 0
        for start in range(0, len(perm), bs):
            idx = perm[start:start+bs]; bty = torch.as_tensor(ty[idx],dtype=torch.long)
            wid, ln, valid, _ = tensor_batch([tx[i] for i in idx])
            optim.zero_grad()
            logit = model(wid, ln, valid)
            loss = standard_ce(logit, bty) if loss_mode == 'standard' else balanced_loss(logit, bty)
            assert torch.isfinite(loss), 'nonfinite loss'
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.)
            optim.step()
            correct += logit.argmax(1).eq(bty).sum().item(); total += len(bty); losses.append(loss.item())
        prob = predict(kind, model, vx)
        m = metric_summary(vy, prob); m['macro_f1'] = float(np.mean([(m['confusion_matrix'][i][i]/max(1,np.sum(np.array(m['confusion_matrix'])[:,i]))) for i in [0,1]]))
        rec = dict(epoch=ep+1, train_loss=float(np.mean(losses)), train_accuracy=correct/total, val=m, fit_rows=len(tx), valid_rows=len(vx), seconds=time.perf_counter()-t)
        hist.append(rec); append_jsonl({'experiment':kind+'_'+name,**rec},LOGS/'reconstructed_training.jsonl')
        print(kind,name,'epoch',ep+1,'train_ce',round(rec['train_loss'],4),'train_acc',round(rec['train_accuracy'],4),'valF1',round(m['macro_f1'],4),'valAcc',round(m['accuracy'],4),'seconds',round(rec['seconds'],1), flush=True)
        key=(m['macro_f1'],m['roc_auc'])
        if best is None or key > best_key:
            best_key=key; best=rec.copy(); stale=0
            torch.save(model.state_dict(),ckpt)
            save_json({'kind':kind,'name':name,'selected_epoch':ep+1, 'validation':m, 'fit_rows':len(tx),'loss':'category-balanced CE' if loss_mode=='balanced' else 'CE',
                       'history':hist,'params':dict(size=len(tx), max_length=280, epochs=epochs,lr=lr,batch_size=bs,patience=patience,seed=2026),
                       'fit_count':int(model.embedding.num_embeddings),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
                       'test_evaluated':False,'total_seconds':time.perf_counter()-tic},record_path)
        else:
            stale += 1
            if stale >= patience: break
    return load_json(record_path)


def final_eval(kind, model, record_path, sequences, labels, name):
    record = load_json(record_path)
    if record.get('test_evaluated'):
        return record
    model.load_state_dict(torch.load(MODELS/f'sealed_{kind}_{name}.pt', map_location='cpu', weights_only=True))
    probs = predict(kind, model, sequences)
    m = metric_summary(labels, probs)
    pred = (probs >= .5).astype(int)
    frame = __import__('pandas').DataFrame(dict(y_true=labels,y_pred=pred,score_pos=probs))
    frame.to_csv(TABLES/f'sealed_{kind}_{name}_test_predictions.csv',index=False)
    record.update(test=m,test_evaluated=True,status='complete')
    save_json(record,record_path)
    print('test',kind,name,m['accuracy'],m['macro_f1'],flush=True)
    return record


def embed_from_sgns(word2id, basis):
    with np.load(basis) as f:
        src = f['sgns'].astype(np.float32); words = f['vocab'].tolist()
    mapping = {w:i for i,w in enumerate(words)}
    matrix = np.random.default_rng(2026).normal(0,.025,(len(word2id),src.shape[1])).astype(np.float32)
    matrix[0] = 0
    overlap = 0
    for w,i in word2id.items():
        j=mapping.get(w)
        if j is not None: matrix[i] = src[j]; overlap += 1
    print('vocab overlap',overlap,'/',len(word2id),flush=True)
    return torch.from_numpy(matrix)


def architecture(kind, mode):
    if kind == 'cnn': p=dict(embed_dim=100,num_filters=100,kernel_sizes=[3,4,5],dropout=.3,network_dropout=.4)
    else: p=dict(embed_dim=100,hidden_dim=64,layers=1,bidirectional=True,dropout=.1,network_dropout=.15)
    if mode != 'random': p['embed_dim']=100
    return p


def main():
    arg=argparse.ArgumentParser(); arg.add_argument('part',choices=['smoke','cnn','lstm','w2v','frozen'])
    arg.add_argument('--size',type=int,default=6000); arg.add_argument('--epochs',type=int,default=2); arg.add_argument('--lr',type=float,default=.001)
    arg.add_argument('--patience',type=int,default=1); arg.add_argument('--new',action='store_true'); arg.add_argument('--threads',type=int,default=4)
    args=arg.parse_args(); torch.set_num_threads(args.threads)
    ids = load_json(PROCESSED/'vocab.json')['word2id']; tx,ty=load_arrays('train'); vx,vy=load_arrays('val')
    if args.part=='smoke':
        p=architecture('cnn','random'); m=build_model('cnn',p,None,2026); fit('cnn',tx,ty,vx,vy,m,'smoke',size=64,epochs=1); return
    if args.part in ('cnn','lstm'):
        kind=args.part; p=architecture(kind,'random'); m=build_model(kind,p,None,2026)
        name=f'{args.size}_lr{args.lr}_e{args.epochs}'; rec=fit(kind,tx,ty,vx,vy,m,name,size=args.size,epochs=args.epochs,lr=args.lr,patience=args.patience)
        sx,sy=load_arrays('test'); final_eval(kind,m,rec.with_suffix('.json'),sx,sy,name)
    if args.part in ('w2v','frozen'):
        from src.stage import train_w2v_current
        arr=train_w2v_current()
        if args.part=='w2v': return
        basis=PROCESSED/'w2v_task_fit.npz'
        for kind in ['cnn','lstm']:
            p=architecture(kind,'frozen')
            mat=embed_from_sgns(ids,basis)
            m=build_model(kind,p,mat,2026)
            m.embedding.weight.requires_grad_(False)
            name=f'w2v_{args.size}_lr{args.lr}_e{args.epochs}'
            rec=fit(kind,tx,ty,vx,vy,m,name,size=args.size,epochs=args.epochs,lr=args.lr,patience=args.patience)
            sx,sy=load_arrays('test'); final_eval(kind,m,rec.with_suffix('.json'),sx,sy,name)


if __name__=='__main__': main()
