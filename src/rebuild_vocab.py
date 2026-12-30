"""Archive-driven rebuild: never reuse token arrays or vocabulary from an older pipeline."""
from collections import Counter
import hashlib
from scipy.sparse import csr_matrix, vstack
import pandas as pd
import numpy as np
import tarfile
from .common import PROCESSED, RAW, load_json, save_json, word2vec_tokenize
from .w2v_build import MAX_LEN


def run():
    audit=load_json(PROCESSED/'audit.json')
    assert audit['official_boundary'] is True
    data=pd.read_parquet(PROCESSED/'imdb_split.parquet',columns=['raw','id','label','split','source'])
    read = {}
    with tarfile.open(RAW/'aclImdb_v1.tar.gz','r:gz') as tf:
        for m in tf:
            parts=m.name.split('/')
            if not m.isfile() or len(parts)!=4 or parts[2] not in ('pos','neg','unsup') or not m.name.endswith('.txt'):
                continue
            rel=m.name.split('/',1)[1]
            if parts[1] in ('train','test'):
                read[rel]=tf.extractfile(m).read().decode('utf-8')
    assert len(read)==75000, len(read)
    actual_archive_hash=hashlib.file_digest(open(RAW/'aclImdb_v1.tar.gz','rb'),'sha256').hexdigest()
    assert actual_archive_hash=='c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe'
    save_json({'archive_sha256':actual_archive_hash,'archived_texts':len(read),
               'source':str(RAW/'aclImdb_v1.tar.gz'),'note':'Use text only from verified original archive, not extracted legacy copies.'},PROCESSED/'archive_audit.json')
    docs=[]
    score_vectors=[]
    score_values=[]
    for part in ('train','test'):
        lines=(RAW/'aclImdb'/part/'labeledBow.feat').read_text(encoding='utf-8').splitlines()
        assert len(lines)==25000 if part=='train' else 25000
        if part=='train':
            for line in lines:
                values=line.split()
                score_values.append(int(values[0]))
                for entry in values[1:]:
                    j,v=entry.split(':'); score_vectors.append((len(score_values)-1,int(j),int(v)))
    bow_words=(RAW/'aclImdb'/'imdb.vocab').read_text(encoding='utf-8').splitlines()
    bow_index={w:i for i,w in enumerate(bow_words)}
    scores=csr_matrix(([v for _,_,v in score_vectors],([r for r,_,_ in score_vectors],[c for _,c,_ in score_vectors])),
                      shape=(len(score_values),len(bow_words)),dtype=np.float32)
    scores.data=np.log1p(scores.data)
    scores.data/=np.repeat(np.sqrt(scores.multiply(scores).sum(1).A1),np.diff(scores.indptr))
    score_values=np.asarray(score_values,dtype=np.int8)

    for row in data.itertuples(index=False):
        if row.split!='test':
            first=read[row.source].replace('<br /><br />',' ')
            docs.append((row.source,row.split,' '.join(first.split()),row.label))
    assert len(docs)==25000 and sum(r[1]=='val' for r in docs)==2500
    checked_stems=Counter()
    for part in ('train','val'):
        subset=[(r,read[r[0]]) for r in docs if r[1]==part]
        assert len(subset)==(22500 if part=='train' else 2500), (part,len(subset))
        rr=[];cc=[];vv=[];selected=[]
        # Sparse BOW vectors and exact lexical content are compared once in
        # small chunks. The highest cosine similarity must match the rating.
        for start in range(0,len(subset),256):
            block=subset[start:start+256]
            for k,(original_row,full) in enumerate(block):
                first=full.replace('<br /><br />',' ')
                assert ' '.join(first.split())==original_row[2]
                wc=Counter(bow_index[w] for w in word2vec_tokenize(first) if w in bow_index)
                rr.extend([k]*len(wc)); cc.extend(wc.keys()); vv.extend(wc.values())
            qa=csr_matrix((vv,(rr,cc)),shape=(len(block),len(bow_words)),dtype=np.float32)
            qa.data=np.log1p(qa.data); qa.data/=np.repeat(np.sqrt(qa.multiply(qa).sum(1).A1),np.diff(qa.indptr))
            sims=(qa@scores.T).toarray(); nn=sims.argmax(1)
            for k,(row,_) in enumerate(block):
                stem,sp,txt,label=row; j=int(nn[k]); score=int(score_values[j]); maxsim=float(sims[k,j])
                assert maxsim>.94 and (score>=7)==(label==1), (stem,sp,label,score,maxsim)
                selected.append((stem,sp,txt,label,maxsim,score))
            rr=[];cc=[];vv=[]
        docs=[r for r in docs if r[1] not in ('train','val')]+[r[:4] for r in selected]
        checked_stems.update(r[4] for r in selected)
        print(part,'verified by lexicon nearest-neighbour',len(selected),'min cosine',min(r[4] for r in selected),flush=True)
    counts=Counter()
    fit=[]
    for source,split,raw,label in docs:
        ids=word2vec_tokenize(raw.encode('ascii','replace').decode('ascii'))[:MAX_LEN]
        if split=='train': counts.update(ids)
        fit.append(ids)
    chosen=[word for word,count in sorted(counts.items(),key=lambda wc:(-wc[1],wc[0])) if count>=2 and word.isalnum()][:29998]
    assert len(chosen)>10000, len(chosen)
    word2id={'<pad>':0,'<unk>':1,**{word:i+2 for i,word in enumerate(chosen)}}
    save_json({'name':'vocab','raw_sizes':{k:len(set(word2vec_tokenize(r.encode('ascii','replace').decode('ascii'))[:MAX_LEN])) for k in ['train','val']},
               'fit_rows':22500,'max_vocab':30000,'min_count':2,'word2id':word2id,'counts':{w:counts[w] for w in chosen},
               'source':'re-tokenized archive reviews, scores checked against training/validation labels; fit from train rows, official test excluded'},PROCESSED/'vocab.json')
    for split,key in [('train_fit','train'),('val','val')]:
        offs=[0]; vals=[]
        for (source,sp,raw,label),words in zip(docs,fit):
            if sp!=key: continue
            encoded=[word2id.get(word,1) for word in words]
            vals.extend([len(encoded),*encoded]); offs.append(len(vals))
        assert len(offs)-1==(22500 if key=='train' else 2500),len(offs)
        assert np.array_equal(np.asarray(data.loc[data.split.eq(key)].label),(np.asarray([r[3] for r in docs if r[1]==key]))),'labels do not align'
        np.savez_compressed(PROCESSED/f'encoded_{split}.npz',offsets=np.asarray(offs,dtype=np.int64),values=np.asarray(vals,dtype=np.int32),
                            labels=np.asarray([r[3] for r in docs if r[1]==key],dtype=np.int8))
        print(split,'records',len(offs)-1,'vocab',len(word2id),'values',len(vals),flush=True)
    save_json({'raw_vocab':max(x['raw_sizes'].values()),'actual_vocab':len(word2id),'docs':25000,'max_length':MAX_LEN,
               'verified_against':['raw archive','raw cached review','score-based label','split row order']},PROCESSED/'verified_vocab_contract.json')


if __name__=='__main__':
    run()
