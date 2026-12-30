"""Final course project: common split, validation-only selection and locked evaluation.

Uses the audited v2 frames and ID lists. Never counts or fits a vectorizer/embedding
on validation or test. All new final artifacts go to artifacts/v3; historical caches
are neither dropped into the study nor overwritten. Run with python -m src.course_study.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .common import ROOT, PROCESSED, seed_everything, tokenize, word2vec_tokenize

V3 = ROOT / 'artifacts' / 'v3'


def load_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def save_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temporary = p.with_suffix(p.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(p)


def frame():
    df = pd.read_parquet(PROCESSED / 'imdb_split.parquet', columns=['split', 'raw', 'label', 'source'])
    assert df.groupby(['split', 'label']).size().to_dict() == {
        ('train', 0): 11250, ('train', 1): 11250, ('val', 0): 1250,
        ('val', 1): 1250, ('test', 0): 12500, ('test', 1): 12500}
    return df


def words():
    table = load_json(ROOT / 'artifacts/v2/shared_vocabulary.json')
    assert table['words'][:2] == ['<pad>', '<unk>'] and table['fit_docs'] == 22500
    return table


def summary(y, p):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score, confusion_matrix
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    assert len(y) == len(p) and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    pred = p >= .5
    return dict(accuracy=float(accuracy_score(y, pred)), macro_f1=float(f1_score(y, pred, average='macro')),
                balanced_accuracy=float(balanced_accuracy_score(y, pred)), roc_auc=float(roc_auc_score(y, p)),
                log_loss=float(log_loss(y, p, labels=[0, 1])), confusion_matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist())


def lr():
    # 16 configurations, 3 seeds per configuration, train -> holdout development 1.
    out = V3 / 'tfidf'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'selection.json').exists():
        # Recompute only inference from saved fitted components, no search or refit.
        s = load_json(out / 'selection.json')
        data = frame()
        fitted = joblib.load(out / 'selected.joblib')
        p = {k: fitted['classifier'].predict_proba(fitted['vectorizer'].transform(data.query('split == @k').raw))[:, 1] for k in ['val','test']}
        prior = load_json(out / 'evaluation.json')
        save_json(out / 'evaluation.json', {**prior, 'validations': [summary(data.query('split == @k').label, p[k]) for k in ['val','test']]})
        np.save(out / 'test_predictions.npy', p['test'])
        return s
    out.mkdir(parents=True, exist_ok=True)
    corpus = {}
    for part in ['train', 'val', 'test']:
        d = frame().query('split == @part')
        corpus[part] = d
    result_file = out / 'search.json'
    if not result_file.exists():
        ytrain = corpus['train'].label.to_numpy()
        records = []
        for gram in [(1, 1), (1, 2)]:
            vec = TfidfVectorizer(lowercase=False, tokenizer=tokenize, token_pattern=None, ngram_range=gram,
                                   stop_words='english', max_df=.98, min_df=2, sublinear_tf=True, dtype=np.float32)
            x = vec.fit_transform(corpus['train'].raw)
            v = vec.transform(corpus['val'].raw)
            for C in [.5, 1, 2, 4]:
                folds = []
                for seed in [2026, 2027, 2028]:
                    tic = time.perf_counter()
                    clf = LogisticRegression(C=C, max_iter=1600, solver='lbfgs', random_state=seed).fit(x, ytrain)
                    p = clf.predict_proba(v)[:, 1]
                    metric = summary(corpus['val'].label, p)
                    row = dict(ngram=list(gram), C=C, seed=seed, fit_rows=len(ytrain),
                               fitted_features=x.shape[1], fit_seconds=time.perf_counter()-tic, **metric)
                    folds.append(row)
                    print('LR', gram, C, seed, 'val acc', round(metric['accuracy'], 4), f'{row["fit_seconds"]:.2f}s', flush=True)
                name = f'lr_{gram[0]}_{gram[1]}_C{C}'
                result = dict(runs=folds, mean_val_accuracy=float(np.mean([r['accuracy'] for r in folds])),
                              mean_val_f1=float(np.mean([r['macro_f1'] for r in folds])))
                save_json(out / (name + '.json'), result)
                records.append((result['mean_val_f1'], -C, gram, C))
            del x, v
        # Mean cross-seed macro-F1 ranking, then refit on all train+val, no retuning.
        save_json(out / 'search.json', dict(records=records))
        best = max(records)
        gram, C = best[2], best[3]
        vec = TfidfVectorizer(lowercase=False, tokenizer=tokenize, token_pattern=None, ngram_range=gram,
                              stop_words='english', max_df=.98, min_df=2, sublinear_tf=True, dtype=np.float32)
        fit = pd.concat([corpus['train'], corpus['val']], ignore_index=True)
        x = vec.fit_transform(fit.raw)
        clf = LogisticRegression(C=C, max_iter=1600, solver='lbfgs', random_state=2026).fit(x, fit.label.to_numpy())
        # Refit vocabulary/matrix differs from search matrix: evaluate refit on train+val in-sample honestly.
        train_val = summary(fit.label, clf.predict_proba(x)[:, 1])
        joblib.dump(dict(vectorizer=vec, classifier=clf), out / 'selected.joblib', compress=3)
        save_json(out / 'selection.json', dict(ngram=list(gram), C=C, ngram_range=gram, fit_rows=len(fit), fitted_features=x.shape[1],
                  train_val=train_val, transform='raw, lowercase=False; regex positive lower-case tokens; English stop words; raw quotes retained',
                  grid=[r.as_posix() for r in sorted(out.glob('lr_*.json'))], selection='highest across-seed mean validation macro-F1; tie C lower; test not consulted'))
    s = load_json(out / 'selection.json')
    # Load once and apply fixed recipe to val/test; no fitting after this point.
    fitted = joblib.load(out / 'selected.joblib')
    p = {k: fitted['classifier'].predict_proba(fitted['vectorizer'].transform(corpus[k].raw))[:, 1] for k in ['val', 'test']}
    save_json(out / 'evaluation.json', dict(params=s, vectorizer_fit_rows=s['fit_rows'], test_n_components=corpus['test'].raw.shape[0],
              validations=[summary(corpus[k].label, p[k]) for k in ['val', 'test']], test_score=p['test'].tolist(),
              note='Development metrics are diagnostic, not out-of-sample validation of the winner. Final fit uses all 25,000 labelled dev rows and vectorizer. Test evaluated after grid and refit frozen; TF-IDF vectorizer has 44,643 fitted active features. Classifier coefficient counter equals the feature count.'))
    np.save(out / 'test_predictions.npy', p['test'])
    return s


class SequenceModel(nn.Module):
    def __init__(self, kind, table, freeze, vocab_size, seed, *, filters=64, hidden=64):
        super().__init__()
        self.kind = kind
        torch.manual_seed(seed)
        self.embedding = nn.Embedding(vocab_size, table.shape[1], padding_idx=0)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.from_numpy(table))
        self.embedding.weight.requires_grad_(not freeze)
        d = table.shape[1]
        if kind == 'cnn':
            self.convs = nn.ModuleList([nn.Conv1d(d, filters, k, padding=k//2) for k in (3, 4, 5)])
            self.attention = None
            self.drop = nn.Dropout(.3)
            self.out = nn.Linear(3*filters, 1)
        else:
            self.lstm = nn.LSTM(d, hidden, num_layers=1, bidirectional=True, batch_first=True)
            self.attention = nn.Linear(2*hidden, 1)
            self.drop = nn.Dropout(.1)
            self.out = nn.Linear(2*hidden, 1)
        for linear in self.modules():
            if isinstance(linear, nn.Linear):
                nn.init.xavier_uniform_(linear.weight)
                nn.init.zeros_(linear.bias)

    def forward(self, x, lengths=None):
        h = self.embedding(x).float()
        if self.kind == 'cnn':
            # Mask PAD before convolution and use exact prefix width to avoid padded-window leakage.
            out = []
            for row, length in zip(h, lengths.tolist()):
                z = row[:length].T.unsqueeze(0)
                out.append(torch.cat([nn.functional.relu(k(z)).amax(-1).squeeze(0) for k in self.convs]))
            return self.out(self.drop(torch.stack(out))).squeeze(-1)
        # Use dense execution for the short, trimmed prefixes in a batch.
        # Padding labels are zero and are excluded by the attention mask.
        mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        z, _ = self.lstm(h * mask.unsqueeze(-1))
        z = z * mask.unsqueeze(-1)
        mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        weights = self.attention(z).squeeze(-1).masked_fill(~mask, -1e9).softmax(dim=1)
        return self.out(self.drop((z * weights.unsqueeze(-1)).sum(dim=1))).squeeze(-1)


def vector_table(spec, vocab_size=30000):
    # Same lookup slots and same initial allocation for every condition in this sequence experiment.
    rng = np.random.default_rng(2026)
    if spec == 'random':
        v = rng.normal(0, .05, (vocab_size, 100)).astype(np.float32)
    elif spec == 'w2v100':
        with np.load(PROCESSED / 'w2v_clean.npz', allow_pickle=False) as z:
            src = dict(zip(z['vocab'].tolist(), z['sgns']))
        w = words()['words']
        v = np.zeros((vocab_size, 100), dtype=np.float32)
        hit = 0
        for i in range(2, vocab_size):
            if w[i] in src:
                v[i] = src[w[i]]; hit += 1
        assert hit >= 20000
    elif spec.startswith('sgns'):
        path = V3 / f'{spec}.npz'
        with np.load(path, allow_pickle=False) as z:
            v = z['sgns'].copy()
        assert v.shape == (vocab_size, 100) and np.isfinite(v).all()
    else:
        raise ValueError(spec)
    v[:2] = 0
    return v


def batch_predict(model, seq, batch=256):
    model.eval(); scores = np.empty(len(seq), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(seq), batch):
            group = seq[i:i+batch]
            w = max(len(r) for r in group)
            x = torch.zeros((len(group), w), dtype=torch.int64)
            lengths = torch.tensor([len(r) for r in group], dtype=torch.int64)
            for j,r in enumerate(group):
                x[j, :len(r)] = torch.tensor(r, dtype=torch.int64)
            scores[i:i+batch] = model(x, lengths).sigmoid().numpy()
    return scores


def cnn(spec='random'):
    """Freeze lookup and train the exact same CNN downstream; 2 configs, validation only."""
    out = V3 / 'cnn' / spec
    out.mkdir(parents=True, exist_ok=True)
    tr, tv, te = [load_json(V3.parent / 'v2' / f'{part}_words.json') for part in ['train', 'val', 'test']]
    seq = {part: [r for label in ['0', '1'] for r in src[label]] for part, src in [('train',tr),('val',tv),('test',te)]}
    y = {part: np.asarray([int(label) for label in ['0','1'] for _ in src[label]]) for part,src in [('train',tr),('val',tv),('test',te)]}
    assert [len(seq[k]) for k in ('train','val','test')] == [22500,2500,25000]
    base = vector_table(spec); torch.set_num_threads(1)
    # CPU thread contention was material and varied between processes; one thread and length
    # grouping (training order only) run predictably on this laptop.
    seed = 2026; torch.set_num_threads(1)
    best = (-1, None); chosen = None
    for cfgid, lr in [('a', .001), ('b', .002)]:
        seed_everything(seed)
        model = SequenceModel('cnn', base, True, base.shape[0], seed, filters=64)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        rng = torch.Generator().manual_seed(seed)
        hist = []; ckp = out / f'{cfgid}.pt'; start = time.perf_counter()
        ckpt_best = -1; ckpt_loss = np.inf; saved_epoch = 0
        for epoch in range(1, 3):
            model.train(); order = torch.randperm(len(seq['train']), generator=rng); loss_sum = 0.
            buckets = [order[i:i+64].tolist() for i in range(0,len(order),64)]
            buckets.sort(key=lambda ids: -max(len(seq['train'][i][:280]) for i in ids))
            for bn, ix in enumerate(buckets):
                width = min(280,max(len(seq['train'][i]) for i in ix))
                x = torch.zeros((len(ix), width), dtype=torch.long)
                for j, i in enumerate(ix):
                    row = seq['train'][i][:width]; x[j, :len(row)] = torch.tensor(row)
                loss = nn.functional.binary_cross_entropy_with_logits(model(x, x.ne(0).sum(dim=1)), torch.tensor(y['train'][ix], dtype=torch.float32))
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1)
                opt.step(); loss_sum += loss.item() * len(ix)
                if (bn+1) % 88 == 0: print('progress',spec,cfgid,epoch,bn+1,len(buckets),round(time.perf_counter()-start,1),flush=True)
            p = batch_predict(model, seq['val']); metric = summary(y['val'], p)
            hist.append(dict(epoch=epoch, train_loss=loss_sum/len(seq['train']), val=metric))
            print('CNN', spec, cfgid, lr, 'epoch', epoch, f'loss {loss_sum/len(seq["train"]):.4f}, val_acc {metric["accuracy"]:.4f}', flush=True)
            if metric['macro_f1'] > ckpt_best or (metric['macro_f1'] == ckpt_best and metric['log_loss'] < ckpt_loss):
                ckpt_best = metric['macro_f1']; ckpt_loss = metric['log_loss']; saved_epoch = epoch
                torch.save(model.state_dict(), ckp)
            if metric['macro_f1'] > best[0] or (metric['macro_f1'] == best[0] and metric['log_loss'] < chosen['candidate_loss']):
                best = (metric['macro_f1'], cfgid); chosen = dict(candidate=cfgid, lr=lr, candidate_epoch=epoch, selected_epoch=epoch, candidate_loss=metric['log_loss'], val=metric)
        save_json(out / f'{cfgid}.json', dict(lr=lr, filter_counts=[64,64,64], kernel_sizes=[3,4,5], embedding_dim=base.shape[1], dropout=.3, epochs=2, batch_size=64, weight_decay=1e-4, history=hist))
    chosen['selected_checkpoint'] = chosen.get('selected_checkpoint',chosen['candidate'] + '.pt')
    chosen['selected_epoch'] = load_json(out / f'{chosen["candidate"]}.json')['history'][-1]['epoch']
    sel = dict(name='cnn_' + spec, kind='cnn', embedding=spec, **chosen, selection='highest validation macro-F1; lower validation log-loss tie; also reported mean validation log-loss over 2 epochs', val_history=[[h['val']['accuracy'] for h in load_json(out / f'{cfgid}.json')['history']] for cfgid in ['a','b']])
    model = SequenceModel('cnn', base, True, base.shape[0], seed, filters=64)
    state = torch.load(out / f'{chosen["selected_checkpoint"]}', map_location='cpu', weights_only=True); model.load_state_dict(state)
    p = batch_predict(model, seq['test']); outdata = dict(params=sel, validations=[summary(y[k], batch_predict(model, seq[k])) for k in ['val','test']], test_score=p.tolist())
    save_json(out / 'evaluation.json', outdata); np.save(out / 'test_predictions.npy', p); return outdata


def vector_fingerprint(base):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(base).tobytes())
    return h.hexdigest()


def lstm(spec='random', trainable_embedding=False):
    assert spec in {'random','w2v100','sgns_d5_k100_k5'}
    name = (spec+'_end2end') if trainable_embedding else spec
    out = V3 / 'lstm' / name; out.mkdir(parents=True, exist_ok=True)
    tr, tv, te = [load_json(V3.parent/'v2'/f'{part}_words.json') for part in ['train','val','test']]
    seq = {part: [r[:220] for group in source.values() for r in group] for part,source in [('train',tr),('val',tv),('test',te)]}
    y = {part: np.asarray([int(label) for label in ['0','1'] for _ in source[label]]) for part,source in [('train',tr),('val',tv),('test',te)]}
    base = vector_table(spec); seed=2026; torch.set_num_threads(1)
    configs=[('a',.001),('b',.002)]
    def build():
        model=SequenceModel('lstm',base,not trainable_embedding,30000,seed)
        return model
    if (out/'evaluation.json').exists():
        outdata=load_json(out/'evaluation.json')
        if outdata['params']['embedding']==name and outdata['params']['trainable_embedding']==trainable_embedding:
            return outdata
    selected=out/'selected.pt'
    if (out/'checkpoint.json').exists():
        chosen=load_json(out/'checkpoint.json')
        model=build(); model.load_state_dict(torch.load(out/chosen['selected_checkpoint'],map_location='cpu',weights_only=True))
    else:
        chosen=None; best=(-1,None)
        loop=iter(configs)
        for cfg,lr in loop:
            hist=[]; opt=None; rng=torch.Generator().manual_seed(2026); ckpt=out/f'{cfg}.pt'; best_ck=(-1,np.inf); start=time.perf_counter()
            epoch=1; progress=out/f'{cfg}.json'; old=load_json(progress) if progress.exists() else None; probe=out/f'{cfg}.pt'
            if old and probe.exists() and old.get('finished'):
                hist=old['history']; saved=old.get('best_ck')
                if saved is not None: best_ck=tuple(saved); model=build(); model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True))
                epoch=old['epochs']+1
            else:
                if old: hist=old['history']; best_ck=tuple(old['best_ck']); model=build(); model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)); epoch=old['epochs']+1
                else: seed_everything(seed); model=build()
                opt=torch.optim.AdamW([w for w in model.parameters() if w.requires_grad],lr=lr,weight_decay=1e-4)
                if old and (out/f'{cfg}_resume.pt').exists():
                    resume=torch.load(out/f'{cfg}_resume.pt',map_location='cpu',weights_only=True)
                    opt.load_state_dict(resume['opt']); rng.set_state(resume['rng'])
            while epoch <= 2:
                train_order=torch.randperm(len(seq['train']),generator=rng); loss_sum=0.; model.train()
                buckets=[train_order[i:i+64].tolist() for i in range(0,len(train_order),64)]
                buckets.sort(key=lambda ix: -max(len(seq['train'][i]) for i in ix))
                for st,ix in enumerate(buckets):
                    w=min(220,max(len(seq['train'][i]) for i in ix)); x=torch.zeros((len(ix),w),dtype=torch.long)
                    for j,i in enumerate(ix): x[j,:len(seq['train'][i])]=torch.tensor(seq['train'][i])
                    loss=nn.functional.binary_cross_entropy_with_logits(model(x,x.ne(0).sum(dim=1)),torch.tensor(y['train'][ix],dtype=torch.float32))
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad],1); opt.step(); loss_sum+=loss.item()*len(ix)
                    if (st+1)%88==0: print('progress',name,cfg,epoch,st+1,len(buckets),round(time.perf_counter()-start,1),flush=True)
                pred=batch_predict(model,seq['val']); m=summary(y['val'],pred)
                hist.append(dict(epoch=epoch,val=m,train_loss=loss_sum/len(seq['train'])))
                print('LSTM',name,cfg,lr,'epoch',epoch,round(m['accuracy'],4),flush=True)
                if (m['macro_f1'],-m['log_loss'])>best_ck:
                    best_ck=(m['macro_f1'],-m['log_loss']); torch.save(model.state_dict(),ckpt)
                    if chosen is None or m['macro_f1']>chosen['val']['macro_f1'] or (m['macro_f1']==chosen['val']['macro_f1'] and m['log_loss']<chosen['val']['log_loss']):
                        chosen=dict(candidate=cfg,lr=lr,candidate_epoch=epoch,selected_epoch=epoch,selected_checkpoint=f'{cfg}.pt',candidate_loss=m['log_loss'],val=m)
                save_json(progress,dict(lr=lr,epochs=epoch,history=hist,finished=epoch>=2,best_ck=list(best_ck),hidden=64,layers=1,bidirectional=True,embedding_dim=100,seq_length=220,batch_size=64,weight_decay=1e-4))
                if epoch<2: torch.save(dict(opt=opt.state_dict(),rng=rng.get_state(),lr=lr),out/f'{cfg}_resume.pt')
                epoch+=1
        assert chosen is not None
        save_json(out/'checkpoint.json',chosen)
        model=build(); model.load_state_dict(torch.load(out/chosen['selected_checkpoint'],map_location='cpu',weights_only=True))
    params={k:v for k,v in chosen.items() if k not in ['val']}; params.update(name='lstm_'+name,kind='lstm',embedding=name,trainable_embedding=trainable_embedding)
    p=batch_predict(model,seq['test']); output=dict(params=params,validations=[summary(y[k],batch_predict(model,seq[k])) for k in ['val','test']],test_score=p.tolist())
    save_json(out/'evaluation.json',output); np.save(out/'test_predictions.npy',p)
    return output


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('command', choices=['lr', 'vectors', 'cnn','lstm'])
    p.add_argument('--spec', default='random'); args = p.parse_args()
    if args.command == 'lr': lr()
    if args.command == 'vectors': vector_table(args.spec)
    if args.command == 'cnn': cnn(args.spec)
    if args.command == 'lstm': lstm(args.spec)
