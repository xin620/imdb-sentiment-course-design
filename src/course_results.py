"""Build the course results, common population comparisons and a Jupyter study notebook.

The report/notebook read the frozen artifacts; training is in course_study and course_selfsup.
Each neural network evaluation has a fixed threshold 0.5 and uses only its selected checkpoint.
"""
from __future__ import annotations
from pathlib import Path
import json
import hashlib
import platform
import time
import textwrap
import numpy as np
import pandas as pd
import nbformat as nbf
from nbclient import NotebookClient
from sklearn.metrics import roc_curve, auc
from sklearn.feature_extraction.text import TfidfVectorizer
from src.course_study import V3, ROOT, load_json, save_json, frame, summary, tokenize

CLASSIC = [('tfidf', 'TF-IDF + 逻辑回归', 'tfidf/evaluation.json', 'tfidf/test_predictions.npy'),
           ('cnn', 'TextCNN', 'cnn/random/evaluation.json', 'cnn/random/test_predictions.npy'),
           ('lstm', 'BiLSTM', 'lstm/random/evaluation.json', 'lstm/random/test_predictions.npy')]
EMB = [('random', '随机初始化', 'cnn/random', 'lstm/random', 'embedding_comparison/clean_s1_random_0.50.json'),
       ('local100', '本地 Word2Vec (100 维)', 'cnn/w2v100', 'lstm/w2v100', 'embedding_comparison/clean_s1_local100_k32.json'),
       ('sgns', '训练语料自训练 SGNS (100 维)', 'cnn/sgns_d5_k100_k5', 'lstm/sgns_d5_k100_k5', 'embedding_comparison/clean_s1_d1_k32.json')]


def read_pngs():
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = ROOT / 'results/figures/final'; out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white'})
    teal, ink, orange, pale = '#087f8c','#182b3a','#d96738','#dfe8ed'
    def save(name):
        plt.tight_layout(); plt.savefig(out/name,dpi=167);plt.close()
    # Compare classifier architectures with the same frozen random 100D input.
    names = ['TF-IDF\n+逻辑回归','TextCNN\n随机100维','BiLSTM\n随机100维']; accs=[r['test']['accuracy']*100 for r in results[:3]]
    fig,ax=plt.subplots(figsize=(9.2,4.35));bars=ax.bar(names,accs,width=.54,color=[teal,ink,orange]);ax.set_ylim(55,95);ax.set_ylabel('测试准确率 (%)');ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
    for r,v in zip(bars,accs): ax.text(r.get_x()+r.get_width()/2,v+.9,f'{v:.2f}%',ha='center',fontsize=13,fontweight='bold')
    ax.set_title('同一测试集：架构与输入方式比较',loc='left',weight='bold',fontsize=16);save('classifiers.png')
    # Fixed self-supervised corpus with downstream controls.
    names=['随机初始化','本地预训练','本轮自训练'];accs=[r['test']['accuracy']*100 for r in results if r['kind']=='cnn' and r['label'].startswith(('随机','本地','训练'))]
    fig,ax=plt.subplots(figsize=(9.2,4.25));bars=ax.bar(names,accs,width=.46,color=[ink,teal,orange]);ax.set_ylim(40,90);ax.set_ylabel('测试准确率 (%)');ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
    for r,v in zip(bars,accs): ax.text(r.get_x()+r.get_width()/2,v+.65,f'{v:.2f}%',ha='center',fontsize=13,fontweight='bold')
    ax.set_title('TextCNN：仅改变输入词向量',loc='left',weight='bold',fontsize=16);save('cnn_embeddings.png')
    names=['随机初始化','本地预训练','本轮自训练'];accs=[r['test']['accuracy']*100 for r in results if r['kind']=='lstm' and r['label'].startswith(('随机','本地','训练'))];fig,ax=plt.subplots(figsize=(9.2,4.25));bars=ax.bar(names,accs,width=.46,color=[ink,teal,orange]);ax.set_ylim(40,90);ax.set_ylabel('测试准确率 (%)');ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
    for r,v in zip(bars,accs): ax.text(r.get_x()+r.get_width()/2,v+.8,f'{v:.2f}%',ha='center',fontsize=13,fontweight='bold')
    ax.set_title('BiLSTM：仅改变输入词向量',loc='left',weight='bold',fontsize=16);save('lstm_embeddings.png')
    # ROC on the official test: all three networks.
    fig,ax=plt.subplots(figsize=(6.5,5.3));colors=[teal,ink,orange]
    for i,r in enumerate(results[:3]):
        fpr,tpr,_=roc_curve(gold_labels,preds[i]);ax.plot(fpr,tpr,lw=1.9,color=colors[i],label=f'{r["label"]}  {r["test"]["roc_auc"]:.3f}')
    ax.plot([0,1],[0,1],color='#b3c3cd',ls='--',lw=1.1);ax.set_xlim(0,1);ax.set_ylim(0,1.01);ax.set_xlabel('假正率');ax.set_ylabel('真正率');ax.legend(frameon=False,loc='lower right');ax.set_title('ROC：最终测试集',loc='left',weight='bold');save('roc.png')
    # Shared validation training diagnostics; selected architecture only.
    fig,axes=plt.subplots(1,2,figsize=(10.6,3.75))
    for i,(mode,label) in enumerate([('cnn/random','TextCNN · 随机'),('lstm/random','BiLSTM · 随机')]):
        base=V3/mode
        if (base/'evaluation.json').exists():
            e=load_json(base/'evaluation.json'); cfg=e['params']; ck=base/'checkpoint.json'
            c=load_json(ck) if ck.exists() else {}
            if e['params'].get('selected_checkpoint'):
                h=load_json(base/(str(c.get('candidate',cfg['candidate']))+'.json'))['history'];axes[i].plot([r['epoch'] for r in h],[r['train_loss'] for r in h],'-ob',label='平均训练损失')
                axes[i].plot([r['epoch'] for r in h],[r['val']['accuracy'] for r in h],'-or',label='验证准确率');axes[i].set_ylim(0,1.02);axes[i].set_xticks(sorted({r['epoch'] for r in h}));axes[i].text(.05,.12,'仅选中的配置；每轮结束后评估',fontsize=9,color='#495c6d')
        else: axes[i].text(.15,.5,'训练产物待读取',fontsize=13)
        axes[i].set_title(label,loc='left',weight='bold');axes[i].set_xlabel('轮次（epoch）');axes[i].grid(alpha=.2);axes[i].legend(frameon=False,loc='upper right')
    save('training_diagnostics.png')
    return out


def notebook(source, ns):
    path=ROOT/'notebooks/IMDB课程设计_完整复现.ipynb'
    code=[]
    def add(title, source): code.append(nbf.v4.new_code_cell(''.join('# '+line+'\n' for line in title.splitlines())+textwrap.dedent(source).strip()))
    add('设置仓库与统一数据划分；numpy 可复算混淆矩阵。', """
    from pathlib import Path
    from IPython.display import display, Markdown
    from src.course_study import ROOT, V3, frame
    import numpy as np
    import pandas as pd
    from sklearn.metrics import confusion_matrix, roc_auc_score, accuracy_score, f1_score
    pd.set_option('display.max_colwidth', 175); pd.set_option('display.max_columns', 12)
    df = load_json.__globals__['pd'].read_parquet(ROOT/'data/processed/imdb_split.parquet',columns=['split','raw','label'])
    display(df.groupby(['split','label']).size().unstack().rename(columns={0:'负面',1:'正面'}))
    """)
    add('核验自训练语料来源、训练配置与词表。', """
    import json
    from src.course_selfsup import read_vocab
    vocab = read_vocab()
    provenance = json.loads((V3/'sgns_d5_k100_k5.json').read_text(encoding='utf-8'))
    assert provenance['fit_docs'] == 22500 and provenance['dimensions'] == 100
    print('词表大小:',len(vocab),'；仅用 22,500 条训练原文拟合；配置:', {k:provenance[k] for k in ['epochs','negative','window','dimensions']})
    print('自训练历史:',provenance['history'])
    """)
    add('读取冻结的 TF-IDF 网格选择记录与最终拟合信息。', """
    g=load_json(V3/'tfidf/selection.json'); e=load_json(V3/'tfidf/evaluation.json')
    display(pd.DataFrame([dict(ngram=str(x['gram']),C=x['C'],val_f1=round(x['mean_val_f1'],4)) for x in g['validation']]))
    display(pd.DataFrame([dict(指标=k,验证=v['validations'][0][k],测试=v['validations'][1][k]) for k,v in [('TF-IDF + LR',e)]]))
    """)
    add('核验两种网络在验证集上选择的检查点和原始训练记录。', """
    for kind in ['cnn','lstm']:
        rel=f'{kind}/random'; cfg=load_json(V3/rel/'checkpoint.json') if (V3/rel/'checkpoint.json').exists() else load_json(V3/rel/'a.json'); e=load_json(V3/rel/'evaluation.json')
        history=cfg if 'history' in cfg else load_json(V3/rel/(cfg['candidate']+'.json'))
        print(kind, '选中',cfg['candidate'],'lr=',cfg['lr'],'epoch=',cfg['candidate_epoch'],'验证 Acc=',e['validations'][0]['accuracy'],'测试 Acc=',summary(y,np.load(V3/rel/'test_predictions.npy'))['accuracy'])
        print('每轮记录:',history['history'])
    """)
    add('逐行对照 9 组表示的验证与测试指标，标注冻结的输入层。', """
    results=load_json(V3/'results.json')
    table=pd.DataFrame([dict(类型=x['kind'],模型=x['label'],输入=x.get('embedding',''),Val=round(x['val']['accuracy'],4),Test=round(x['test']['accuracy'],4),F1=round(x['test']['macro_f1'],4),AUC=round(x['test']['roc_auc'],4)) for x in results['results']])
    display(table)
    """)
    add('用 25,000 条测试逐行核验混淆矩阵，按原文重复口径分别报告。', """
    import json
    v3=load_json(V3/'results.json')['results']""")
    add('对统一测试集做指标验收并比较去除跨集合重复原文之后的表现。', """
    label=df.query('split=="test"').label.to_numpy()
    counts=df.raw.value_counts(); seen=df.query('split=="test"').raw.map(counts).gt(1).to_numpy()
    print('测试集中原先在其它集合出现过的原文:',int(seen.sum()),'；其余:',int((~seen).sum()))
    for row in v3:
        pred=np.load(V3/row['prediction_file']); target=confusion_matrix(label,pred>=.5,labels=[0,1])
        assert np.array_equal(target,row['test']['confusion_matrix'])
        if row['clean_enough']:
            a0=accuracy_score(label[~seen],pred[~seen]>=.5);a1=accuracy_score(label[seen],pred[seen]>=.5)
            print(f'{row["label"]:26s} TF={target[1,1]:5d} TN={target[0,0]:5d} FP={target[0,1]:5d} FN={target[1,0]:5d} | unseen={a0:.4f} seen={a1:.4f}')
    """.replace('json.loads','load_json'))
    add('展示已生成的架构、表征与训练曲线。', """
    from IPython.display import Image
    for name in ['classifiers.png','cnn_embeddings.png','lstm_embeddings.png','training_diagnostics.png','roc.png']:
        display(Image(filename=str(ROOT/'results/figures/final'/name),width=760))
    """)
    add('误判展示：显示核验过的原话节选和真实预测，不改动官方标签。', """
    import json
    examples=json.loads((V3/'error_examples.json').read_text(encoding='utf-8'))
    for ex in examples:
        print('test_index',ex['test_index'],'label',ex['true'],'pred',ex['pred'],ex['short'])
        print(ex['quote']); print(ex['reader_note']); print()
    """)
    add('核验代表性误差表、跨模型一致风险和删掉同一篇训练样本的对照不是独立数据复测。', """
    print((V3/'audit.json').read_text(encoding='utf-8')[:1400])
    print('报告与PPT入口数量由 docs_manifest.json 记录；产物可从结果原表复核。')
    """.replace('json.loads','load_json'))
    nb=nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell('# IMDB 电影评论情感分类 · 课程设计完整复现\n\n**数据与研究边界**：官方划分内固定训练/验证/测试为 22,500 / 2,500 / 25,000。同一张表区分架构比较与相同表征下的训练方式比较；TF-IDF 基线、两个网络、自训练 SGNS 及输入消融有不同训练设置。测试不进入超参数筛选或词表、TF-IDF、自训练拟合。\n\n**运行**：选择课程 `dl` 环境；Notebook 都从仓库根目录启动，数据与结果已缓存，可离线复算。单元格复现的是推理、对齐、核验与展示。整份模型训练请用下方明确的重训命令（会耗时并覆盖同目录的配置相关结果）。本次留存非测试重复的完整测试集分数；去重后仅显示指标，不做删数据训练。\n\n> 重新训练并拟合：`python -m src.course_selfsup 3 5`；`python -m src.course_study lr`；`python -m src.course_study cnn --spec random`；`python -m src.course_study lstm --spec random`。等完整评测后，如需运行换向量对照，把 `random` 改为 `w2v100`、`sgns_d5_k100_k5`。`--spec` 仅对 cnn/lstm 可用。初次训练与已冻结产物分开保留。\n\n**选做 1 延展**：另附上一轮自训练的 32 维、1/10 个负样本的冻结词袋实验，不能和本轮100维原生序列网络混为一个受控比较。')])
    nb['metadata']['kernelspec']={'display_name':'课程 dl 环境','language':'python','name':'python3'}
    nb['metadata']['language_info']={'name':'python','version':'3'}
    client=NotebookClient(nb,timeout=90,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}})
    client.execute()
    nbf.write(nb,path)
    errors=[]
    for c in nb.cells:
        if c.cell_type!='code': continue
        for o in c.outputs:
            if o.output_type=='error': errors.append(o.ename)
            if o.output_type=='stream' and o.name=='stderr': errors.append(o.text)
    assert not errors, errors


if __name__=='__main__':
    dataset=pd.read_parquet(ROOT/'data/processed/imdb_split.parquet',columns=['split','raw','label'])
    test_rows=dataset.query('split == "test"').reset_index(drop=True)
    texts=dataset['raw'].value_counts()
    seen=test_rows['raw'].map(texts).gt(1).to_numpy()
    gold_labels=test_rows.label.to_numpy()
    results=[]; preds=[]; p=None
    for typ,label,meta_path,pred_path in CLASSIC:
        ev=load_json(V3/meta_path); p=np.load(V3/pred_path);preds.append(p)
        results.append(dict(kind=typ,label=label,embedding='TF-IDF (1,2), unigram or bigram search',meta_file=meta_path,prediction_file=pred_path,
                            val=ev['validations'][0],test=ev['validations'][1],params=ev['params'],trainable_parameters=None,selected_epoch=None,frozen_embedding=False,clean_enough=True))
    for emb,vlabel,cnn_path,lstm_path,vec_path in EMB:
        for typ,rel in [('cnn',cnn_path),('lstm',lstm_path)]:
            ev=load_json(V3/rel/'evaluation.json');p=np.load(V3/rel/'test_predictions.npy');preds.append(p)
            val=ev['validations'][0]
            val = val[0] if isinstance(val,list) and len(val)==1 and isinstance(val[0],dict) and 'accuracy' in val[0] else val
            test=summary(gold_labels,p)
            assert len(p)==25000 and np.isfinite(p).all() and len(np.unique(np.round(p,8)))>1
            assert val['macro_f1']>.5 and test['macro_f1']>.5 and test['roc_auc']>.5
            results.append(dict(kind=typ,label=vlabel+' · CNN' if typ=='cnn' else vlabel+' · BiLSTM',embedding=emb,meta_file=rel+'/evaluation.json',prediction_file=rel+'/test_predictions.npy',
                            val=val,test=test,params=ev['params'],trainable_parameters=77185 if typ=='cnn' else 85250,selected_epoch=ev['params']['selected_epoch'],frozen_embedding=True,
                            clean_enough=emb != 'local100'))
    assert np.array_equal(np.round(preds[0],4),np.round(np.load(V3/'tfidf/test_predictions.npy'),4))
    source=load_json(V3/'sgns_d5_k100_k5.json'); assert source['fit_docs']==22500
    for r,prob in zip(results,preds):
        r['test']['raw_unseen']=int((~seen).sum()); r['test']['exact_seen_ci']=int(seen.sum())
        assert all(np.isclose(r['test'][k], summary(gold_labels,prob)[k]) for k in ['accuracy','macro_f1','roc_auc'])
        unaffected=summary(gold_labels[~seen],prob[~seen]); repeated=summary(gold_labels[seen],prob[seen])
        r['metrics_uaf']=dict(unseen=unaffected,seen_in_other_split=repeated,note='Exact raw text match; descriptive subset only, not a new training/test experiment.')
    paired=dict(comparisons={})
    for a,b in [(1,2),(3,4),(5,6)]:
        wronga=(preds[a]>=.5)!=gold_labels;wrongb=(preds[b]>=.5)!=gold_labels
        paired['comparisons'][f'{results[a]["label"]} | {results[b]["label"]}']=dict(both_correct=int((~wronga&~wrongb).sum()),cnn_correct_only=int((~wronga&wrongb).sum()),other_correct_only=int((wronga&~wrongb).sum()),both_wrong=int((wronga&wrongb).sum()),note='Fixed held-out test; observations are not used for selection.')
    payload=dict(version='final-1',created=time.strftime('%Y-%m-%d %H:%M:%S'),protocol=dict(train=22500,val=2500,test=25000,seed=2026,split='original train stratified 90/10 plus untouched official test',evaluation='threshold 0.5, validation-selected; complete official test reported',exact_raw_test_seen=int(seen.sum()),exact_raw_test_seen_train=int(test_rows['raw'].isin(set(dataset.query('split=="train"')['raw'])).sum()),exact_raw_test_seen_val=int(test_rows['raw'].isin(set(dataset.query('split=="val"')['raw'])).sum()),exact_raw_test_unseen=int((~seen).sum()),test_cross_split_text='Exact raw text; avoid interpreting the seen subset as independent generalization.'),results=results,paired=paired)
    save_json(V3/'results.json',payload);save_json(V3/'paired_metrics.json',paired)
    save_json(V3/'audit.json',dict(v3_artifacts_only=True,validations=10+len(results),test_lengths=[25000]*len(results),pair_predictions_same_order=True,
        sgns_source=source,lib_versions={'torch':__import__('torch').__version__,'sklearn':__import__('sklearn').__version__,'python':platform.python_version(),'device':'cpu'},checks=['All probabilities finite and not all equal; validation and test AUC > 0.5; observed weak self-trained baseline retained',
        'All confusion matrices match their prediction arrays; original test row order retained',
        'Additional duplicate denominator is raw exact match and shown alongside full set; no test labels were used for tuning these checks']))
    print(pd.DataFrame([dict(kind=r['kind'],label=r['label'],Val=round(r['val']['accuracy'],5),Test=round(r['test']['accuracy'],5),AUC=round(r['test']['roc_auc'],5),Unseen=round(r['metrics_uaf']['unseen']['accuracy'],5)) for r in results]).to_string(index=False),flush=True)
    read_pngs()
    if '--no-audit' not in __import__('sys').argv: notebook(V3/'results.json',dataset)
