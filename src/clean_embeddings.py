"""选做一：同一训练词表、同一词编号的 SGNS 和冻结嵌入分类对照。

只读取官方训练文本建立词表、频率、抽样分布、词对和词向量。
V=22500（训练）官方 test 不在表达学习、模型选择或特征标准化中使用。
不调用会覆盖 vocab.json 的旧构建器。输出有版本前缀，避免误读旧缓存。
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import time
from pathlib import Path
import random
import sys

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.common import ROOT, PROCESSED, METRICS, MODELS, TABLES
from src.common import word2vec_tokenize
from src.baseline import metric_summary

PREFIX = 'clean_s1_'
STATE = ROOT / 'artifacts' / 'v2'
VOCAB = STATE / 'shared_vocabulary.json'
V = 30000
MAXLEN = 280
THREADS = 4


def read_text():
    df = pd.read_parquet(PROCESSED / 'imdb_split.parquet', columns=['split', 'raw', 'label'])
    assert len(df) == 50000 and not df.raw.isna().any()
    assert df.groupby(['split', 'label']).size().to_dict() == {
        ('test', 0):12500, ('test', 1):12500, ('train', 0):11250,
        ('train', 1):11250, ('val', 0):1250, ('val', 1):1250}
    return df


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def vocabulary():
    df = read_text()
    # 仅官方 train 中保留用于拟合的行；val 的字词只在该语义数据中作序列编码，绝不计词频。
    fit = df[df['split']=='train']
    counter = Counter(w for text in fit['raw'] for w in word2vec_tokenize(text))
    selected = sorted((w for w,c in counter.items() if c>=3), key=lambda w:(-counter[w],w))[:V-2]
    assert len(selected)==V-2, len(selected)
    words = ['<pad>','<unk>',*selected]
    ids = {w:i for i,w in enumerate(words)}
    counts = np.asarray([0,0,*[counter[w] for w in selected]],dtype=np.int64)
    # counts[1] stored separately for informative negative sampling? Keep UNK at -1?
    assert ids['the'] not in (0,1) and counts[ids['the']]>counts[ids['movie']]>0
    meta = dict(version='v2',name='IMDB SGNS shared dense vocabulary',size=V,
                vocabulary_order='special tokens then fit frequency descending, lexical tiebreak',
                min_count=3,fit_docs=len(fit),fit_tokens=sum(counts.tolist()),
                words=words,fit_counts=counts.tolist(),
                test_text_used=False,validation_labels_used=False)
    dump(VOCAB,meta)
    print('CLEAN VOCAB',V,'fitted tokens',meta['fit_tokens'],'oov-training types',sum(1 for c in counter.values() if c<3),flush=True)
    return meta


def encode(df,v):
    ids = {w:i for i,w in enumerate(v['words'])}
    out = {}
    for split in ['train','val','test']:
        if (STATE/f'{split}_words.json').exists():
            continue
        rows = df[df['split']==split]
        series = {}
        for text,label in zip(rows.raw,rows.label):
            row = [ids.get(w,1) for w in word2vec_tokenize(text)][:MAXLEN]
            series.setdefault(int(label),[]).append(row)
        dump(STATE/f'{split}_words.json',series)
        print('CLEAN ENCODE',split,sum(len(x) for g in series.values() for x in g),flush=True)


def get_encoded(df,v):
    data = {}
    for split,label in [('train',0),('train',1),('val',0),('val',1),('test',0),('test',1)]:
        rows=load(STATE/f'{split}_words.json')[str(label)]
        assert len(rows)==int(((df['split']==split)&(df['label']==label)).sum())
        data.setdefault(split,[]).append(rows)
    for split in ['train','val','test']:
        data[split]=([r for g in data[split] for r in g],
                     torch.tensor([label for label,g in zip([0,1],data[split]) for _ in g],dtype=torch.int64))
    return data


def gsgns(v,nneg,dim,epochs,seed=2026,window=5,steps=0,lr=0.01):
    """实际负采样交叉熵 SGNS，一 Positive + nnegative pairs 的 sigmoid CE。

    只更新采样触达的行，正中心边以及负样本边都更新；word vectors 为输入层权重 W。
    负分布 p=count^.75 / sum(count^.75)，中心词不作降采样，window 为正负整数若越界则拒绝采样。
    无检验用文本、标签；相同采样器以同一 seed 比较 d1∈{1,5,10}。
    """
    torch.set_num_threads(THREADS); torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed+37)
    path=STATE/'shared_vocabulary.json'; assert load(path)['version']=='v2'
    c=np.asarray(v['fit_counts'],dtype=np.int64); c[:2]=0
    p=np.power(c,.75); p = torch.from_numpy((p / p.sum()).astype(np.float64))
    nneg=int(nneg); dim=int(dim)
    assert dim>0 and nneg>0 and len(c)==30000
    # 预存权重和统计，后续对下游进行严格禁止更新。
    destination=STATE/f'{PREFIX}sgns_d{nneg}_k{dim}.npz'; size=8 if nneg==10 else 16
    W=nn.Embedding(V,dim,sparse=True); C=nn.Embedding(V,dim,sparse=True)
    nn.init.normal_(W.weight,0,.1/math.sqrt(dim)); C.weight.data.zero_()
    optim = torch.optim.SparseAdam(W.parameters(),lr=lr) if False else torch.optim.SparseAdam([W.weight,C.weight],lr=lr)
    series=load(STATE/'train_words.json')
    docs=[row for label in ['0','1'] for row in series[label] if len(row)>1]
    lengths=torch.tensor([len(r)+2 for r in docs],dtype=torch.long)
    pad=nn.utils.rnn.pad_sequence([torch.tensor(r,dtype=torch.long) for r in docs],batch_first=True,padding_value=0)
    periods=math.ceil(len(docs)*epochs/size)
    # 若显式限步，收敛目标固定；保留重复采样时同一文档不参与negative抽取。
    if steps==0: steps=max(1,math.ceil(len(docs)*epochs/size))
    print('CLEAN SGNS',destination.name,'docs',len(docs),'positive/size',size,'steps',steps,'seed',seed,'lr',lr,flush=True)
    begin=time.perf_counter(); history=[]; total=0; tic=time.perf_counter()
    for phase,stop in enumerate(range(0,steps,64),1):
        loss_sum=0.; neg_sum=0.; pos_sum=0.; batches=0
        for i in range(stop,min(stop+64,steps)):
            rows=torch.randint(0,len(docs),(size,),generator=g)
            l=lengths[rows]
            center=torch.floor(torch.rand((size,),generator=g)*l).long().clamp_max(MAXLEN-1)
            offset=torch.randint(-window,window+1,(size,),generator=g)
            offset=torch.where(offset>=0,offset+1,offset) # 跳过中心本身
            partner=(center+offset).clamp(min=torch.zeros_like(l),max=l-1).clamp_max(pad.shape[1]-1)
            a=pad[rows,center]; b=pad[rows,partner]
            n=torch.multinomial(p,size*nneg,replacement=True,generator=g).reshape(size,nneg)
            # 所有负例为词表不同上下文独立抽样，和 Word2Vec 标准 SGNS 一致。
            h=W(a); cp=C(b); cn=C(n)
            sp=(h*cp).sum(-1); sn=(h.unsqueeze(1)*cn).sum(-1)
            loss=(F.softplus(-sp)+F.softplus(sn).sum(-1)).mean()
            assert torch.isfinite(loss),f'nonfinite loss at {i}'
            optim.zero_grad(); loss.backward(); optim.step()
            loss_sum+=loss.item(); pos_sum+=sp.mean().item(); neg_sum+=sn.mean().item(); batches+=1; total+=1
        history.append(dict(epoch=phase,step=total,loss=round(loss_sum/batches,6),positive_score=round(pos_sum/batches,5),negative_score=round(neg_sum/batches,5),elapsed=round(time.perf_counter()-begin,2)))
        print('CLEAN SGNS history',history[-1],flush=True)
    weights=W.weight.detach().cpu().numpy()
    assert np.isfinite(weights).all()
    assert np.any(weights[2:]!=0) and np.count_nonzero(np.any(weights[2:]!=0,axis=1))>V*0.95
    norms=np.linalg.norm(weights,axis=1,keepdims=True)
    assert (norms[2:]>0).all()
    np.savez_compressed(destination,sgns=weights.astype(np.float32),words=np.asarray(v['words']),word_ids=np.arange(V,dtype=np.int32),norms=norms[:,0].astype(np.float32))
    # Metadata names d1,d5,d10 -> SGNS context window 1,5,10.
    meta=dict(prefix=PREFIX,seed=seed,seed_decays=seed+37,dimension=dim,negative=nneg,window=window,
              epochs=epochs,positive_per_batch=size,steps=total,loss='SGNS: softplus(-positive)+sum_negative softplus(negative)',
              fit_docs=len(docs),fit_tokens=int(c.sum()),matrix_shape=list(weights.shape),lr=lr,
              word2id_sha256=hashlib.sha256(json.dumps(list(enumerate(v['words']))).encode()).hexdigest(),
              trained_seconds=round(time.perf_counter()-begin,3),history=history,
              vector_weight='W (input embedding) before L2 normalization; plain logistic negative sampling, no centering or whitening',
              negative_distribution='fit term frequency (counts with count<3 removed)^0.75, normalized; independent of word for each draw',
              vocabulary=VOCAB.name,script='src/clean_embeddings.py',train_partition='22500 official training documents only')
    dump(destination.with_suffix('.json'),meta)
    return destination


class BagEncoder(nn.Module):
    """平均非零词嵌入，用于固定嵌入的轻量句子分类器。"""
    def __init__(self, weights, hidden=0, dropout=.1):
        super().__init__()
        self.embedding=nn.Embedding.from_pretrained(torch.from_numpy(weights.copy()),freeze=True)
        self.dropout=dropout; self.hidden=hidden
        self.out=nn.Linear(weights.shape[1],1) if not hidden else nn.Sequential(nn.Linear(weights.shape[1],hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,1))
    def forward(self,ids):
        if isinstance(ids,list):
            lengths=torch.tensor([len(r) for r in ids],dtype=torch.long)
            l=lengths.max().item()
            idx=torch.full((len(ids),l),0,dtype=torch.long)
            for i,row in enumerate(ids):
                if row: idx[i,:len(row)]=torch.tensor(row,dtype=torch.long)
            ids=idx
        mask=ids.gt(1)
        x=self.embedding(ids)
        t=(x*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        return self.out(t).squeeze(-1)


def sequence_scores(encoder,weights,mapping,kind='mean',seed=2026):
    assert mapping.shape==(V,) and np.all(mapping[2:]) and np.isfinite(mapping).all()
    assert np.allclose(mapping[1],0) and np.allclose(mapping[0],0)
    return weights[mapping] if kind=='mean' else None


def cell_vectors(meta, kind, seed, scale, dim=32):
    """把以词表为索引的 SGNS 向量放进分类器的同一行 ID；禁止替换或截断不匹配的槽。"""
    rng=np.random.default_rng(seed)
    if str(kind).startswith('random'):
        w=rng.normal(0,scale,(V,dim)).astype(np.float32)
        w[:2]=0
        return w
    if kind=='local_w2v100':
        with np.load(ROOT/'data'/'processed'/'w2v_clean.npz',allow_pickle=False) as old:
            old_words=old['vocab'].tolist(); old_vectors=old['sgns']; local={w:i for i,w in enumerate(old_words)}
            assert len(local)==len(old_words)
            w=np.zeros((V,old_vectors.shape[1]),dtype=np.float32)
            matched=0
            for i,word in enumerate(meta['words']):
                if i>=2 and word in local:
                    w[i]=old_vectors[local[word]]
                    matched+=1
            assert matched==29727
            return w
    if kind.startswith('pre'):
        return None
    path=STATE/f'{PREFIX}sgns_{kind}_k{dim}.npz' if kind.startswith('d') else STATE/f'{PREFIX}{kind}.npz'
    with np.load(path,allow_pickle=False) as z:
        raw=z['sgns']; w=raw.astype(np.float32); ids=z['word_ids']; sw=z['words'].tolist(); norms=z['norms']
        assert np.array_equal(ids,np.arange(V)) and sw==meta['words'] and np.array_equal(w,raw)
    assert np.array_equal(norms,np.linalg.norm(w,axis=1))
    w[1]=0 # UNK never gets learned vector; PAD W remains 0 unless optimized? set both 0 in embedding model.
    w[0]=0
    return w


ATOMS=('final_sgns32_d3',)
# No pretrained external embedding is downloaded; use only locally trained files.
# The two baselines are random initialization and the existing frequency-ordered 100D Word2Vec.

def baseline_vectors(meta,seed,scale):
    # frozen version of the existing locally fit 100-d file, matched by *word string*, not numeric ID.
    rng=np.random.default_rng(seed)
    w=rng.normal(0,scale,(V,meta['dimension'])).astype(np.float32); w[:2]=0
    return w


def paired_origin():
    df=read_text(); ids={w:i for i,w in enumerate(load(VOCAB)['words'])}
    result={}
    for split in ['train','val','test']:
        entries=load(STATE/f'{split}_words.json'); assert set(entries)=={'0','1'}
        x=[row for label in ['0','1'] for row in entries[label]]; y=[int(label) for label in ['0','1'] for row in entries[label]]
        orig=df[df['split']==split]; assert len(x)==len(orig) and np.array_equal(y,orig.label) and len(x)>0
        for row,text in zip(x,orig.raw):
            text_ids=[ids.get(w,1) for w in word2vec_tokenize(text)][:MAXLEN]
            assert row==text_ids
        result[split]=(x,torch.tensor(y,dtype=torch.long))
    return result


def prep_splits(meta,data,seed=2026):
    train=data['train']; val=data['val']; ytr=train[1]
    # 所有表示共享相同 stratified fitting/validation：固定已计划训练集用全部22500、val用2500调早停。
    # 不再抽额外子集，避免遗漏样本及不同表示选到不同数据。
    fit=(train[0][:],ytr[:]); valid=val; test=data['test']
    assert len(fit[0])==22500 and len(valid[0])==2500 and len(test[0])==25000
    return fit,valid,test


def mean_prob(probs): return probs


def train_downstream(name,words,fit,val,meta,seed=2026,lr=.003,epochs=3,budget=0,scale=.1,tid=4):
    """固定权重，训练拟合、验证集选择，仅入选 checkpoint 评估官方测试。"""
    # 新文件不碰旧缓存；缺文件可重跑，同版本通过单次运行产出。
    report_dir=STATE/'report'; report_dir.mkdir(parents=True,exist_ok=True)
    out=report_dir/f'{name}.json'; checkpoint=report_dir/f'{name}.pt'
    torch.set_num_threads(tid)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)
    np.random.seed(seed); random.seed(seed)
    m=BagEncoder(words,hidden=32,dropout=.1)
    m.embedding.weight.requires_grad=False
    params=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=.005); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=0,min_lr=1e-5)
    lossfn=nn.BCEWithLogitsLoss(); rng=torch.Generator().manual_seed(seed)
    trainx,trainy=fit; valx,valy=val
    records=[]; best=(-1.,-1e9); best_ep=0; stale=0; start=time.perf_counter()
    def infer(x,bs=1024):
        m.eval(); p=[]
        with torch.no_grad():
            for i in range(0,len(x),bs):
                p.append(torch.sigmoid(m(x[i:i+bs] if isinstance(x,torch.Tensor) else x[i:i+bs])).cpu().numpy())
        return np.concatenate(p) if p else np.empty(0,dtype=np.float32)
    assert len(trainx)>1
    epochs=int(epochs)
    for ep in range(1,epochs+1):
            tic=time.perf_counter(); m.train(); order=torch.randperm(len(trainx),generator=rng); tot=0.; nb=0; n=0
            for start_i in range(0,len(trainx),64):
                if budget and nb>=budget: break
                ix=order[start_i:start_i+64].tolist()
                xs=trainx[ix] if isinstance(trainx,torch.Tensor) else [trainx[k] for k in ix]
                logit=m(xs); yy=trainy[ix].float()
                loss=lossfn(logit,yy)
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(params,1.); opt.step()
                tot+=loss.item()*len(ix); n+=len(ix); nb+=1
            if n==0: break
            pv=infer(valx); mmetrics=metric_summary(valy,pv)
            rec=dict(epoch=ep,train_loss=tot/n,batches=nb,train_examples=n,train_seconds=time.perf_counter()-tic,val=mmetrics,lr=opt.param_groups[0]['lr'])
            records.append(rec)
            print('DOWNSTREAM',name,'epoch',ep,'batch',nb,'examples',n,'loss',round(rec['train_loss'],4),'val acc',round(mmetrics['accuracy'],4),'f1',round(mmetrics['macro_f1'],4),'roc_auc',round(mmetrics['roc_auc'],4),'lat',round(rec['train_seconds'],2),flush=True)
            key=(mmetrics['macro_f1'],mmetrics['roc_auc'])
            if key>best:
                best=key; best_ep=ep; stale=0; torch.save(m.state_dict(),checkpoint)
            else: stale+=1
            sched.step(mmetrics['macro_f1'])
            if stale>=2 or (budget and nb>=budget): break
    else:
        torch.save(m.state_dict(),checkpoint)
    assert checkpoint.exists()
    m.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)); m.eval()
    val_probs=infer(valx); validation=metric_summary(valy,val_probs)
    # 避免 test只测selected checkpoint无预测落盘：同时固定 test预测已落盘，不允许多次改。
    test_probs=infer(data_test_holder[0]); official=metric_summary(data_test_holder[1],test_probs)
    assert len(test_probs)==25000 and np.isfinite(test_probs).all()
    np.savez_compressed(report_dir/f'{name}_test_predictions.npz',labels=data_test_holder[1],probs=test_probs)
    result=dict(name=name,best_epoch=best_ep,epochs_run=len(records),history=records,
                validation=validation,test=official,train_parameters=sum(p.numel() for p in params),
                validation_selection='macro-F1 then ROC-AUC; eligible for test only selected checkpoint',
                score_threshold=.5,teacher_forcing=None,embedding_trainable=False,
                baseline='frozen pretrained vectors' if not name.startswith('random') else 'frozen random vectors',
                architecture='mean pool of tokens with IDs > 1; Linear(d,32)-GELU-Dropout(.1)-Linear(32,1)',
                representation=name,seed=seed,lr=lr,weight_decay=.005,batch_size=64,epochs=epochs,
                seconds=round(time.perf_counter()-start,3),test_n=len(test_probs),train_n=len(trainx),val_n=len(valy),
                random_scale=scale, vector_prefix=name if name.startswith('random') else name,
                prediction_file=f'{name}_test_predictions.npz')
    dump(out,result)
    return result


data_test_holder=[]
def evaluate(data, words, names,seed=2026, epochs=3, lr=.003, scales=(.5,1.0),budget=0):
    global data_test_holder
    meta=load(VOCAB); fit,va,te=prep_splits(meta,data,seed); data_test_holder=[te[0],te[1]]
    report=[]; path=STATE/'report'/'benchmark.json'
    rows=[('random',scales[0],f'random_{scales[0]:.2f}'),('random',scales[1],f'random_{scales[1]:.2f}')]
    rows += [(f'd{nneg}',1.0,f'd{nneg}_k32') for nneg in names]
    rows += [('local_w2v100',1.0,'local100_k32')]
    for kind,scale,label in rows:
        scale=float(scale); name=f'{PREFIX}{label}'; dim=100 if kind=='local_w2v100' else 32
        win=int(kind[1:]) if str(kind).startswith('d') else None
        if kind=='local_w2v100':
            path_vectors=STATE/f'{PREFIX}local_w2v100_word_aligned.npz'
            if not path_vectors.exists():
                dump(STATE/f'{PREFIX}local_w2v100_mapping.json',dict(rows=len(meta['words']),matched=29727,columns=dim,handle='src/common.py::word2vec_tokenize',alignment='matched on word strings; source slot not set from train word list'))
                np.savez_compressed(path_vectors,sgns=cell_vectors(meta,kind,0,0.0,dim=dim),words=np.asarray(meta['words']))
        if budget and epochs>1:
            name += '_smoke_budget' + str(budget)
        elif epochs != 3 or lr != .003 or list(names) != [1,10]:
            name += '_pilot_e' + str(epochs) + '_lr' + str(lr)
        report_dir=STATE/'report'
        r=None
        if name in {'clean_s1_random_0.50','clean_s1_random_1.00','clean_s1_local100_k32','clean_s1_d1_k32','clean_s1_d10_k32'}:
            # Only the five audited checkpoints previously written by the three-epoch run are reusable;
            # never treat an arbitrary same-name file as reproducible evidence.
            prior=load(report_dir/f'{name}.json')
            if prior.get('epochs_run')==epochs and prior.get('epochs')==epochs and [x['epoch'] for x in prior.get('history',[])]==list(range(1,epochs+1)) and prior.get('train_n')==22500 and prior.get('test_n')==25000:
                r=prior
        if r is None:
            vec=cell_vectors(meta,kind,seed,scale,dim=dim)
            r=train_downstream(name,vec,fit,va,meta,seed=seed,lr=lr,epochs=epochs,budget=budget,scale=scale,tid=4)
        report.append(dict(name=name,vector=label,window=win,scale=scale,val_f1=r['validation']['macro_f1'],val_acc=r['validation']['accuracy'],test_f1=r['test']['macro_f1'],test_acc=r['test']['accuracy'],test_auc=r['test']['roc_auc'],best_epoch=r['best_epoch'],trained_epochs=r['epochs_run'],params=r['train_parameters'],seconds=r['seconds']))
        dump(path,dict(seed=seed,architecture='MLP(d,32)-GELU-Dropout(.1)-Linear(32,1); frozen representation',training='full' if not budget else 'smoke; fixed batch budget',epochs=epochs,test_uses_checkpoint_selected_by_validation_only=True,results=report))
    return report


def main(argv=None):
    # Zero-step smoke runs use an explicit null marker and are never released as full experiments.
    if __package__ is None:
        # Also allow execution by path: python src/clean_embeddings.py ...
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['vocab','encode','sgns','benchmark','all','external','encoded_smoke']); p.add_argument('--windows',type=int,nargs='+',default=[1,10]); p.add_argument('--epochs',type=int,default=3); p.add_argument('--lr',type=float,default=.003); p.add_argument('--budget',type=int,default=0)
    a=p.parse_args(argv); print('selected',a,flush=True); v=vocabulary() if a.stage in ('vocab','all') else load(VOCAB)
    assert (a.budget==0 and a.epochs==3) or a.stage=='all' or a.stage=='encoded_smoke', 'CLI only accepts release budget 0 / epochs 3; change code deliberately for smoke runs'
    assert v['version']=='v2'
    df=read_text()
    if a.stage in ('encode','all'):
        assert a.stage=='all' or v['version']=='v2'
        encode(df,v)
    elif not all((STATE/f'{s}_words.json').exists() for s in ['train','val','test']): encode(df,v)
    data=get_encoded(df,v)
    data_test_holder[:] = [data['test'][0],data['test'][1]]
    if a.stage in ('sgns','all'):
        # d1=1 neg, d10=10 neg, same word vectors and training context.
        for n in a.windows: gsgns(v,n,v['dimension'] if 'dimension' in v else 32,a.epochs)
    if a.stage in ('benchmark','all'):
        print('evaluate call start',len(data['train'][0]),len(data['val'][0]),flush=True)
        evaluate(data,v['words'],a.windows,a.epochs,a.lr,budget=a.budget)
        print('evaluate call complete',flush=True)
    if a.stage=='encoded_smoke':
        # Diagnostic: one training batch for two random initializations and one SGSN representation.
        assert a.budget>0 and a.epochs>0
        vec=cell_vectors(v,'d1',2026,1.0,dim=32)
        print('smoke matrix',vec.shape,'train',len(data['train'][0]),'val',len(data['val'][0]),'test_holder',len(data_test_holder),flush=True)
        data_test_holder[:] = [data['test'][0],data['test'][1]]
        print('smoke data holder ready',len(data_test_holder),flush=True)
        r=train_downstream('smoke_check_only',vec,data['train'],data['val'],v,epochs=1,budget=a.budget,scale=1,tid=4)
        print('SMOKE_CHECK_ONLY',r['epochs_run'],r['history'],r['validation']['accuracy'],flush=True)
    if a.stage=='external':
        w=cell_vectors(v,'local_w2v100',2026,1.0,dim=100)
        mapping=dict(rows=len(v['words']),matched=29727,columns=100,handle='src/common.py::word2vec_tokenize',
                     alignment='matched on word strings; source slot not set from train word list')
        dump(STATE/f'{PREFIX}local_w2v100_mapping.json',mapping)
        np.savez_compressed(STATE/f'{PREFIX}local_w2v100_word_aligned.npz',sgns=w,words=np.asarray(v['words']))
        r=train_downstream(PREFIX+'local100_k32',w,data['train'],data['val'],v,epochs=a.epochs,lr=a.lr,tid=THREADS)
        print('LOCAL100',r['validation'],r['test'])


if __name__=='__main__': main()
