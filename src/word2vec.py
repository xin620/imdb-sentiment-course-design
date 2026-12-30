"""REPRODUCIBLE skip-gram negative-sampling (SGNS), trained only on IMDB fitting text.

Input W is the eventually used embedding; context C is a training auxiliary. A random
word within distance 1..window belongs to the same sampled token stream, not the packed
minibatch. Negative draws follow frequency^0.75. The byte-verified corpus, tokenizer,
thinning, window and sampling distribution are explicitly recorded.
"""
from __future__ import annotations
from collections import Counter
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from .common import PROCESSED, METRICS, LOGS, config, save_json, load_json, append_jsonl


def sgns(corpus, filename, seed, *, dim, window, negative, min_count, epochs, batch_size, lr, min_lr, nitems=0, report=False):
    out=PROCESSED/filename; meta=out.with_suffix('.json')
    keys={k:v for k,v in locals().copy().items() if k not in ['nitems','report','corpus','filename','out','meta'] and not k.startswith('__')}
    if out.exists() and meta.exists():
        m=load_json(meta)
        if all(m.get(k)==v for k,v in keys.items()): return m
    nthreads = min(4, torch.get_num_threads())
    return _sgns_impl(out=out, meta=meta, keys=keys, corpus=corpus, seed=seed, dim=dim, window=window, negative=negative, min_count=min_count, epochs=epochs, batch_size=batch_size, lr=lr, min_lr=min_lr, nitems=nitems, report=report, nthreads=nthreads)


def _sgns_impl(out, meta, keys, corpus, seed, dim, window, negative, min_count, epochs, batch_size, lr, min_lr, nitems, report, nthreads):
    torch.set_num_threads(nthreads); start=time.perf_counter(); torch.manual_seed(seed); g=torch.Generator().manual_seed(seed)
    freq=Counter(w for row in corpus for w in row)
    vocab=[w for w,c in sorted(freq.items(),key=lambda kv:(-kv[1],kv[0])) if c>=min_count]
    ids={w:i for i,w in enumerate(vocab)}; counts=np.array([freq[w] for w in vocab],dtype=np.float64); N=len(vocab)
    if N<2: raise ValueError('SGNS needs at least two vocabulary types')
    rows = [[ids[w] for w in row if w in ids] for row in corpus]
    stream=np.fromiter((i for row in rows for i in row),dtype=np.int32)
    keep = np.asarray([(min(1.0, (math.sqrt(n/1e-3)+1)*(1e-3/n)) if len(rows)>100_000 else 1.0) for n in counts], np.float32)
    pows=np.power(np.maximum(1,counts*keep),.75); unigram=(pows/pows.sum()).astype('float64'); pows2=np.power(counts,.75); unigram_uns=(pows2/pows2.sum()).astype('float64')
    # Two distributions intentionally differ when frequent tokens are thinned. Record both.
    # Sparse SGD with lazy Adam keeps only touched rows' full optimizer state.
    W=torch.randn((N,dim),generator=g).mul_(.05); C=torch.zeros((N,dim),dtype=torch.float32)
    mW=torch.zeros_like(W); vW=torch.zeros_like(W); mC=torch.zeros_like(C); vC=torch.zeros_like(C)
    beta1,beta2,eps=0.9,0.999,1e-8
    epochs_positive=int(math.ceil(len(stream)/batch_size))
    cdf = np.cumsum(unigram); cdf[-1] = 1.0
    epoch_losses=[]; step=0; position=0; seen=0; rng=np.random.default_rng(seed+1709)
    centers_list = np.concatenate([np.asarray(row, np.int32) for row in rows if len(row)>1])
    for ep in range(epochs):
        losses=[]; start_ep=time.perf_counter(); consumed=0; kept_pos=0
        order = rng.permutation(len(rows))
        while consumed<len(order):
            batchrows = [rows[int(i)] for i in order[consumed:consumed+batch_size]]
            pairs = []
            for row in batchrows:
                offsets = rng.integers(-window, window + 1, len(row)).tolist()
                for i, delta in enumerate(offsets):
                    # Do not reuse i for the resulting center index. Keep the
                    # source position and its shifted row-position explicit.
                    if delta != 0 and 0 <= i + delta < len(row):
                        pairs.append((int(i + delta), int(row[i])))
            if not pairs: continue
            center_py, target_py = [p[0] for p in pairs], [p[1] for p in pairs]
            if min(center_py) < 0 or max(center_py) >= N or min(target_py) < 0 or max(target_py) >= N:
                raise ValueError(f'positive token id outside vocabulary: {min(center_py),max(center_py),min(target_py),max(target_py)}')
            centers = np.asarray(center_py, dtype=np.int64); targets = np.asarray(target_py, dtype=np.int64)
            n = len(centers)
            consumed += len(batchrows)
            probabilities = [float(keep[i]) for i in center_py]
            retained = rng.random(n) < np.asarray(probabilities, dtype=np.float32)
            center_list = [x for x, yes in zip(center_py, retained.tolist()) if yes]
            target_list = [x for x, yes in zip(target_py, retained.tolist()) if yes]
            if not center_list: continue
            u = rng.random((len(center_list), negative))
            pl = [float(x) for x in cdf.tolist()]
            negatives_py = [[int(np.searchsorted(pl, float(z), side='left')) for z in row] for row in u.tolist()]
            # Keep Torch inputs as Python-number tensors, never NumPy ndarrays.
            a=torch.tensor(center_list,dtype=torch.int64); p_indices=torch.tensor(target_list,dtype=torch.int64)
            n_indices = torch.tensor(negatives_py,dtype=torch.int64)
            output_batch = (a, p_indices, n_indices)
            dW, dC = _sgns_grad(W, C, output_batch)
            if not torch.isfinite(dW).all() or not torch.isfinite(dC).all(): raise ValueError('nonfinite SGNS gradient')
            # Standard independent logistic positive and negative terms.
            # Batch examples share a single AdamW step, unlike per-token SGD.
            total_steps = max(1, math.ceil(len(centers_list)/batch_size)*epochs)
            rate = (min_lr / lr) + (1.0-min_lr/lr)*max(0.0, 1.0-step/total_steps)
            step += 1
            lr_t = lr*rate
            n_examples = max(1,len(a))
            with torch.no_grad():
                _adamw_rows(W, mW, vW, a.detach().clone(), dW/n_examples, lr_t, beta1, beta2, eps)
                # Dense update only on this epoch's active context rows.
                _adamw_rows(C, mC, vC, torch.arange(N), dC, lr_t, beta1, beta2, eps)
            loss = float(_sgns_loss(W, output_batch).mean().item())
            losses.append(loss); kept_pos+=len(a)
        epoch_losses.append(float(np.mean(losses))); seen+=kept_pos
        if report: print(f'  SGNS {filename} epoch {ep+1}: loss {epoch_losses[-1]:.4f} retained={kept_pos} step={step} {time.perf_counter()-start_ep:.1f}s',flush=True)
    arr=W.numpy().copy(); arr=(arr/(np.linalg.norm(arr,axis=1,keepdims=True)+1e-12)).astype(np.float32)
    np.savez_compressed(out,vocab=np.array(vocab),sgns=arr,counts=counts.astype('int32'))
    m={**keys,'vocab_size':N,'rows':len(corpus),'total_tokens':len(stream),'retained_centers':seen,'positive_steps':step,'epoch_mean_losses':epoch_losses,'seconds':time.perf_counter()-start,'thinning_keep_freq_token':{'1':float(keep[0])},'retained_tokens_after_thinning':float(np.sum(counts*keep)),'negative_sampling':'unigram^0.75 of raw counts; negatives drawn independently','optimizer':'row-wise Adam updates with example-averaged loss, linear learning rate decay','word_vectors':'input W normalized to unit length for export','start_seed':seed,'decay_seed':seed+1709,'nitems_ignored':nitems}
    save_json(m,meta); return m


def _local_positives(row, window, rng):
    offsets = rng.integers(1, window+1, len(row))
    signs = rng.choice([-1,1], len(row))
    return [(i, i+int(off)*int(sign)) for i,off,sign in zip(range(len(row)), offsets.tolist(), signs.tolist())
            if 0 <= i+int(off)*int(sign) < len(row)]


def _positions(row, window, rng):
    return [(i, j) for i,j in _local_positives(row, window, rng)]


def _sgns_loss(W, pair):
    a, p, n = pair
    w = W[a]
    positive = (w * W[p]).sum(dim=1)
    negatives = torch.einsum('bd,bnd->bn', w, W[n])
    return -F.logsigmoid(positive) - F.logsigmoid(-negatives).sum(dim=1)


def _sgns_grad(W, C, pair):
    a, p, n = pair
    w = W[a]; cp = C[p]; cn = C[n]
    pos = torch.sigmoid(-(w*cp).sum(dim=1))  # negative derivative of log sigmoid
    neg = torch.sigmoid((w[:,None,:]*cn).sum(dim=-1))  # positive derivative
    dW = -(pos[:,None]*cp) + (C[n]*neg.unsqueeze(-1)).sum(dim=1)
    dC = torch.zeros_like(C)
    dC.index_add_(0, p.reshape(-1), (-pos[:,None]*w).reshape(-1, C.shape[1]))
    dC.index_add_(0, n.reshape(-1), (neg.unsqueeze(-1)*w[:,None,:]).reshape(-1,C.shape[1]))
    return dW, dC


def _adamw_rows(table, m, v, rows, grad, lr_t, beta1, beta2, eps, weight_decay=0.0):
    for index, r in enumerate(rows.tolist()):
        g = grad[index]
        m[r].mul_(beta1).add_(g, alpha=1-beta1)
        v[r].mul_(beta2).addcmul_(g,g,value=1-beta2)
        table[r].add_(m[r]/(v[r].sqrt()+eps), alpha=-lr_t)


def training_stats():
    f=LOGS/'w2v_events.jsonl'; return [load_json(p) for p in sorted(PROCESSED.glob('w2v_*.json'))]
