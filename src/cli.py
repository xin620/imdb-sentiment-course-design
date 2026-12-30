"""Command line entry points for the course project. All paths are anchored at project root."""
from __future__ import annotations
import argparse

def main():
    parser=argparse.ArgumentParser(description='IMDB NLP course project (CPU, persistent artifacts)')
    parser.add_argument('--stage',required=True,choices=['data','baseline','screen','w2v','final','paired','evaluate','all'])
    args=parser.parse_args()
    from src.common import paths,config,METRICS,LOGS,PROCESSED,MODELS,TABLES
    paths(); cfg=config()
    if args.stage in ('data','all'):
        from src.data import prepare
        from src.network import prepare as prep_vocab
        print(prepare()); print(prep_vocab())
    if args.stage in ('baseline','all'):
        from src.baseline import search,evaluate
        import inspect
        if not (METRICS/'lr_selected.json').exists(): search()
        if not (METRICS/'lr_final.json').exists(): evaluate()
    if args.stage in ('screen','w2v','all'):
        from src.network import load_seqs,train
        import random
        from itertools import product
        tr,ytr=load_seqs('train'); va,yva=load_seqs('val')
        if args.stage=='screen' or (args.stage=='all' and not (METRICS/'cnn_tuned.json').exists()):
            m=cfg['shared_screen']
            for kind,fmode in product(['cnn','lstm'],['random','w2v']):
                for g in cfg['screen_grid'][kind]:
                    for sd in ([cfg['seed']] if fmode=='random' else [cfg['seed'],cfg['seed']+1]):
                        name=f'screen_{kind}_{fmode}_e{g["embed_dim"]}_lr{g["lr"]}_s{sd}'
                        cfgp={**g,'type':kind,'max_length':m['max_length'],'batch_size':m['batch_size']}
                        train(cfgp,tr,ytr,va,yva,exp_id=name,seed=sd,freeze=fmode=='w2v',basis='w2v_clean.npz' if fmode=='w2v' else None,epochs=m['epochs'],patience=m['patience'],min_epochs=m['min_epochs'],batch_size=m['batch_size'],lr=g['lr'],weight_decay=m['weight_decay'],dirname='screen',once=False,kind=kind)
        if args.stage=='w2v' or not (METRICS/'w2v_selected.json').exists():
            select_model()
    if args.stage in ('final','all'):
        if not (METRICS/'final'/'selected_receipt.json').exists(): final()
    if args.stage in ('paired','all'):
        from src.paired import paired_backbones
        by_type={}
        for kind in ['cnn','lstm']:
            win=__import__('src.common',fromlist=['load_json']).load_json(METRICS/f'w2v_{kind}_selected.json')
            by_type[kind]=win
            wins=paired_backbones(win)
            summarize_pair(kind)
            import pandas as pd
            rows=[]
            for r in wins: rows.append({'type':kind,'table':r['table'],'seed':r['seed'],'val_accuracy':r['val']['accuracy'],'val_macro_f1':r['val']['macro_f1'],'val_auc':r['val']['roc_auc'],'epoch':r['best_epoch'],'seconds':r['seconds']})
            pd.DataFrame(rows).to_csv(TABLES/f'paired_{kind}.csv',index=False)
    if args.stage=='evaluate':
        from src.report import generate
        generate()


def load_models(winner=False):
    from src.common import load_json,METRICS
    return {k:[load_json(p) for p in sorted((METRICS/'screen').glob(f'screen_{k}_*.json'))] for k in ['cnn','lstm']}


def summarize_pair(kind):
    import pandas as pd
    from src.common import load_json,METRICS,TABLES
    fs=sorted((METRICS/'paired').glob(f'{kind}_*.json')); rows=[load_json(f) for f in fs]
    return pd.DataFrame([{'table':r['table'],'seed':r['seed'],'macro_f1':r['val']['macro_f1'],'accuracy':r['val']['accuracy'],'auc':r['val']['roc_auc'],'epoch':r['best_epoch']} for r in rows])


def select_model():
    import pandas as pd
    from src.common import save_json,config
    cfg=config()
    for kind in ['cnn','lstm']:
        rows=load_models()
        grouped=[]
        for g in cfg['screen_grid'][kind]:
            chosen=[]
            for fm in ['random','w2v']:
                rs=[r for r in rows[kind] if r['params']['embed_dim']==g['embed_dim'] and r['seed']==(2026 if fm=='random' else 2027) and r['params']['_basis']==('w2v_clean.npz' if fm=='w2v' else None)]
                if not rs: continue
                chosen.append(rs[0]); grouped.append(rs[0])
            if len(chosen)==2:
                first=chosen[0]
                target=[r for r in rows[kind] if r['params']['embed_dim']==g['embed_dim'] and r['seed']==2026 and r['params']['_basis']=='w2v_clean.npz']
                if target: grouped.append(target[0])
        pd.DataFrame([{'id':r['name'],'kind':r['kind'],'dim':r['params']['embed_dim'],'lr':r['params']['lr'],'seed':r['seed'],'embedding':r['params'].get('_basis'),'val_macro_f1':r['val']['macro_f1'],'val_accuracy':r['val']['accuracy'],'val_auc':r['val']['roc_auc'],'epoch':r['best_epoch'],'seconds':r['seconds']} for r in rows[kind]]).to_csv(METRICS/f'screen_{kind}.csv',index=False)
        eligible=[r for r in rows[kind] if r['params']['_basis']=='w2v_clean.npz' and r['seed']==2026]
        if not eligible: print('pending',kind); continue
        win=max(eligible,key=lambda r:(r['val']['macro_f1'],r['val']['roc_auc'],-r['val']['log_loss']))
        save_json({'kind':kind,'name':win['name'],'params':win['params'],'seed':win['seed'],'basis':win['params']['_basis'],'lr':win['params']['lr'],'val':win['val'],'val_no_test':True},METRICS/f'w2v_{kind}_selected.json')
        print('SELECTED validation-only',kind,win['name'],win['val']['macro_f1'],flush=True)
    return grouped


def final():
    import shutil
    from src.common import save_json,load_json,config
    from src.network import load_seqs,train
    from src.data import load
    cfg=config()
    for kind in ['cnn','lstm']:
        sel=load_json(METRICS/f'w2v_{kind}_selected.json'); m=cfg['shared_screen']; p=sel['params']; sd=sel['seed']
        if (METRICS/'final'/f'{kind}_receipt.json').exists():
            save_json({'kind':kind,'selection':sel,'final_metric':load_json(METRICS/'final'/f'{kind}_receipt.json')['final_metric'],'test_evaluated_on_previously_locked_model':True},METRICS/'final'/f'{kind}_receipt.json')
            continue
        tr,ytr=load_seqs('train'); va,yva=load_seqs('val')
        name=f'{kind}_final'; params={k:v for k,v in p.items() if k not in ['_kind','_basis']}; params.pop('maximum_epochs',None); params['type']=kind; params['max_length']=m['max_length']; params['batch_size']=m['batch_size']
        res=train(params,tr,ytr,va,yva,exp_id=name,seed=sd,freeze=True,basis=sel['basis'],epochs=m['epochs'],patience=m['patience'],min_epochs=m['min_epochs'],batch_size=m['batch_size'],lr=sel['lr'],weight_decay=m['weight_decay'],dirname='final',once=True,scheduler=False,kind=kind)
        save_json({'kind':kind,'selection':sel,'final_metric':res['test'],'test_evaluated_on_previously_locked_model':True},METRICS/'final'/f'{kind}_receipt.json')
        print('LOCKED test',kind,res['test'],flush=True)
    save_json({'order':['cnn','lstm'],'locked_before_evaluation':True},METRICS/'final'/'selected_receipt.json')


if __name__=='__main__': main()
