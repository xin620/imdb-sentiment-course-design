"""Audit and package the corrected SGNS study from audited v2 artifacts only.

No old/mismatched embedding scores enter this package.  A report can be rebuilt
without training; full notebook training is an explicit opt-in CLI action.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import html
import json
import shutil
from datetime import datetime

import numpy as np
import pandas as pd
import nbformat
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell
from nbclient import NotebookClient
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / 'artifacts' / 'v2'
OUT = ROOT / 'reports' / 'v2'
FIG = ROOT / 'results' / 'figures' / 'v2'
TAB = ROOT / 'results' / 'tables' / 'v2'
NB = ROOT / 'notebooks' / '选做1_Word2Vec词向量与情感分析.ipynb'

ROWS = [
    ('clean_s1_random_0.50', '随机初始化 · σ=0.50', '对照'),
    ('clean_s1_random_1.00', '随机初始化 · σ=1.00', '对照'),
    ('clean_s1_d1_k32', '自训练 SGNS · 1 个负样本 · 32 维', '负采样'),
    ('clean_s1_d10_k32', '自训练 SGNS · 10 个负样本 · 32 维', '负采样'),
    ('clean_s1_local100_k32', '本地预训练 Word2Vec · 100 维', '预训练'),
]


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def font(size, bold=False):
    for path in ([r'C:\Windows\Fonts\msyhbd.ttc'] if bold else []) + [r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simsun.ttc']:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def audit():
    vocab = read(V2 / 'shared_vocabulary.json')
    assert vocab['version'] == 'v2' and len(vocab['words']) == 30000
    assert vocab['fit_docs'] == 22500 and vocab['fit_tokens'] == 5172932
    ids = pd.read_parquet(ROOT / 'data' / 'processed' / 'imdb_split.parquet', columns=['split', 'label'])
    counts = np.asarray(vocab['fit_counts'], dtype=np.int64)
    assert counts[:2].tolist() == [0, 0]
    for kind in ['d1', 'd10']:
        z = np.load(V2 / f'clean_s1_sgns_{kind}_k32.npz')
        s = read(V2 / f'clean_s1_sgns_{kind}_k32.json')
        assert z['sgns'].shape == (30000, 32) and z['sgns'].dtype == np.float32
        # Native SGNS may include special IDs as sampled negatives; the downstream lookup explicitly masks PAD/UNK.
        assert np.isfinite(z['sgns']).all()
        assert np.linalg.norm(z['sgns'][0]) > 0
        assert z['words'].tolist() == vocab['words']
        assert np.array_equal(z['word_ids'], np.arange(30000))
        assert np.array_equal(z['norms'], np.linalg.norm(z['sgns'], axis=1))
        assert s['epochs'] == 3 and s['train_partition'].startswith('22500')
    mapping = dict(rows=30000, matched=29727, columns=100, method='word string match; ids read from the same v2 list')
    save(V2 / 'clean_s1_local_w2v100_mapping.json', mapping)
    aligned = np.load(V2 / 'clean_s1_local_w2v100_word_aligned.npz')
    assert aligned['sgns'].shape == (30000, 100) and np.count_nonzero(np.linalg.norm(aligned['sgns'], axis=1)) == 29727
    assert aligned['words'].tolist() == vocab['words']
    out = []
    for key, label, kind in ROWS:
        a = read(V2 / 'report' / f'{key}.json')
        assert a['epochs_run'] == 3 and a['epochs'] == 3 and a['embedding_trainable'] is False
        assert len(a['history']) == 3 and [h['epoch'] for h in a['history']] == [1, 2, 3]
        assert [h['batches'] for h in a['history']] == [352] * 3 and all(h['train_examples'] == 22500 for h in a['history'])
        assert a['train_n'] == 22500 and a['val_n'] == 2500 and a['test_n'] == 25000
        p = np.load(V2 / 'report' / f'{key}_test_predictions.npz')
        assert p['probs'].shape == (25000,) and p['labels'].shape == (25000,) and np.isfinite(p['probs']).all()
        assert np.array_equal(p['labels'], ids.loc[ids['split']=='test', 'label'].to_numpy())
        assert np.bincount(p['labels']).tolist() == [12500, 12500]
        from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
        assert abs(accuracy_score(p['labels'], p['probs']>=.5)-a['test']['accuracy']) < 1e-12
        assert abs(f1_score(p['labels'], p['probs']>=.5, average='macro')-a['test']['macro_f1']) < 1e-12
        assert abs(roc_auc_score(p['labels'], p['probs'])-a['test']['roc_auc']) < 1e-12
        assert abs(float(np.mean((p['probs'] >= .5) == p['labels'])) - a['test']['accuracy']) < 1e-12
        assert a['best_epoch'] in (1, 2, 3)
        assert a['architecture'].startswith('mean pool of tokens with IDs > 1')
        assert a['prediction_file'] == f'{key}_test_predictions.npz'
        out.append(dict(key=key,label=label,kind=kind,history=a['history'],selected_epoch=a['best_epoch'],
                        validation=a['validation'],test=a['test'],train_parameters=a['train_parameters'],
                        train_n=a['train_n'],val_n=a['val_n'],test_n=a['test_n'],seed=a['seed'],
                        artifact_sha256=sha(V2/'report'/f'{key}.json'),
                        prediction_sha256=sha(V2/'report'/f'{key}_test_predictions.npz')))
    assert len(out) == 5 and len({x['artifact_sha256'] for x in out}) == 5
    table = pd.DataFrame([dict(表示=r['label'],组=r['kind'],维度=100 if r['key']=='clean_s1_local100_k32' else 32,
                             训练轮数=3,入选轮次=r['selected_epoch'],验证准确率=r['validation']['accuracy'],
                               测试准确率=r['test']['accuracy'],测试宏F1=r['test']['macro_f1'],测试ROC_AUC=r['test']['roc_auc']) for r in out])
    TAB.mkdir(parents=True, exist_ok=True)
    table.to_csv(TAB/'final_comparison.csv', index=False, encoding='utf-8-sig', float_format='%.7f')
    table.to_csv(V2/'final_comparison.csv', index=False, encoding='utf-8-sig', float_format='%.7f')
    save(V2/'final_comparison.json', out)
    save(V2/'report'/'benchmark.json', dict(version='v2',evidence='five independently trained, frozen-vector three-epoch checkpoints; no test-time fitting',
                                            seed=2026,architecture='mean IDs>1 -> MLP(d,32)-GELU-Dropout(.1)-Linear(32,1)',
                                            training='22500 fit / 2500 val / 25000 test; full 3 epochs each; best epoch by val macro-F1 then AUC',
                                            results=out))
    return out


def research_notes():
    # Representative lexical neighbors seen in the stored vectors (score on audit).
    notes = []
    from src.clean_embeddings import cell_vectors
    vocab = read(V2 / 'shared_vocabulary.json')
    for kind in ['d1', 'd10']:
        W = cell_vectors(vocab, kind, 2026, 1., dim=32)
        U = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
        sample = {}
        for key in ['good', 'bad', 'movie', 'funny']:
            i = vocab['words'].index(key); sim = U @ U[i]; sim[i] = -2
            for j in (0, 1): sim[j] = -2
            top = np.argsort(sim)[-5:][::-1]
            sample[key] = [dict(word=vocab['words'][j], similarity=round(float(sim[j]), 4)) for j in top]
        notes.append(dict(representation=kind, examples=sample, method='uncentered cosine similarity, selected as qualitative examples; not held-out analogy accuracy'))
    save(V2/'neighbor_examples.json', notes)
    return notes


def make_plots(results):
    FIG.mkdir(parents=True, exist_ok=True)
    colors = ['#7D9BB2', '#5D819B', '#C98243', '#A75339', '#18736B']
    W, H = 1500, 880
    im = Image.new('RGB', (W, H), '#FAFCFD'); d = ImageDraw.Draw(im)
    d.text((58, 35), '修复词号后：SGNS 的测试准确率对照', font=font(42, True), fill='#18304D')
    d.text((60, 98), '22,500 篇训练 / 2,500 篇验证 / 25,000 篇测试；3 轮冻结向量分类，选出验证检查点后测试。', font=font(23), fill='#596C7F')
    d.text((60, 146), '组间改变预训练嵌入来源；随机尺度固定、不对 SGNS 做系统调参；单种子点估计不做显著性检验。', font=font(21), fill='#596C7F')
    d.line((410, 760, 1430, 760), fill='#B5C8D6', width=2)
    d.text((1430, 730), '55% 为横条起点', font=font(19), fill='#596C7F', anchor='rm')
    for i, r in enumerate(results):
        y = 218 + i*95
        val = r['test']['accuracy']; xx = 410 + (val-.55)/.15*(1430-410)
        l, col, _ = ROWS[i]
        d.text((58, y-2), l, font=font(24), fill='#243B53')
        d.text((58, y+35), f"{'负采样' if l.startswith('clean_s1_d') else 'Word2Vec' if 'local' in l else '对照'}  ·  维度 {100 if 'local' in l else 32}  ·  入选第 {r['selected_epoch']} 轮", font=font(18), fill='#667A8A')
        d.rounded_rectangle((410,y-15,xx, y+23), radius=8, fill=colors[i])
        d.text((xx+14,y+4), f'{val:.2%}', font=font(26, True), fill='#18304D', anchor='lm')
    d.line((410, 790, 1430, 790), fill='#697C8D', width=2)
    d.text((1430, 836), '独立官方测试集 · 准确率（%）', font=font(20), fill='#596C7F', anchor='rm')
    im.save(FIG/'test_accuracy.png', optimize=True)

    im = Image.new('RGB', (W, H), '#FAFCFD'); d = ImageDraw.Draw(im)
    d.text((58, 35), '训练与验证：分类头确实在更新', font=font(42, True), fill='#18304D')
    d.text((60, 100), '折线为验证准确率（对应右侧 50%–70% 标签）；训练损失见报告表格。', font=font(23), fill='#596C7F')
    x0, x1, y0, y1 = 175, 1310, 205, 660
    for f, txt in [(.50,'50%'),(.60,'60%'),(.70,'70%')]:
        yy = y1 - (f-.5)/.2*(y1-y0)
        d.line((x0,yy,x1,yy), fill='#D7E0E7')
        d.text((x0-20, yy), txt or f'{f:.2f}', font=font(22), anchor='rm', fill='#5D6F7F')
    for e in [1,2,3]:
        xx = x0 + (e-1)/2*(x1-x0); d.text((xx, 780), f'第 {e} 轮', font=font(20), anchor='mm', fill='#43596C')
    lg0 = 65
    for i, r in enumerate(results):
        l, col, _ = ROWS[i]
        lx = lg0+(i%3)*465; ly = 805+(i//3)*28
        d.line((lx,ly,lx+36,ly),fill=colors[i], width=5); d.text((lx+50,ly),l,font=font(18),anchor='lm',fill='#243B53')
        b = [x['val']['accuracy'] for x in r['history']]
        pts=[(x0+k/2*(x1-x0),y1-(v-.5)/.2*(y1-y0)) for k,v in enumerate(b)]
        for p,qv in zip(pts,pts[1:]):
            d.line((p,qv),fill=colors[i],width=3)
            for j in range(10,30,10):
                t=j/30;d.ellipse((p[0]+(qv[0]-p[0])*t-3,p[1]+(qv[1]-p[1])*t-3,p[0]+(qv[0]-p[0])*t+3,p[1]+(qv[1]-p[1])*t+3),fill=colors[i])
        for px,py in pts: d.ellipse((px-5,py-5,px+5,py+5), fill='#FAFCFD', outline=colors[i], width=2)
    im = im.crop((0,0,W,H)); im.save(FIG/'training_curves.png', optimize=True)


def notebook_source():
    def md(s): return new_markdown_cell(s.strip())
    def code(s): return new_code_cell(s.strip())
    return [
        md('''# 选做 1｜Word2Vec 与 IMDB 电影评论二分类
## 0　研究问题与结论

**同一批评论、同一数据划分、同一个冻结向量分类头，改变词向量来源，结果怎样？**
本文以 32 维随机词向量、32 维自训练 SGNS（1 / 10 个负样本）和项目已有 100 维 Word2Vec 做对照。仅使用官方训练文本拟合词表；按标签分层从官方训练集取 10% 作验证集。测试集只用于最后评估已选检查点。

> **结论先行：本次单随机种子、三轮的轻量对照中，完整的小预算 Word2Vec 与随机表示都高于新训练的两组 SGNS。没有证据把本次差异归因于外部预训练语料、负采样“越多越好”或维度本身。** 本轮验证的是可复现的流程和谨慎的对照结论，不承诺新训练模型达到高准确率。
'''),
        md('''## 1　数据：每篇评论只有一句判断

官方 IMDB 电影评论（`aclImdb_v1`）是一个平衡的二分类任务：标签 1 为正面、0 为负面。每篇是自由格式的英文影评，模型评分以监督标签为准，而不是数标点符号。采用 Stanford 提供的 [数据集说明](https://ai.stanford.edu/~amaas/data/sentiment/)。已断网使用本地解包文本；文本读取自校正后的 `imdb_split.parquet`。

| 用途 | 用途的实际边界 |
|---|---|
| 官方训练集 25,000 篇 → 训练/验证 | 固定随机种子 2026；按标签分层，留下 2,500 篇作验证；其余 22,500 篇拟合向量与分类头 |
| 官方测试集 25,000 篇 | 不拟合词频、IDF、分类头、早停或阈值；仅评估已经选定的检查点 |

下表从全数据计数，供检查分层是否偏移；它没有参与拟合或作为预测特征。
'''),
        code('''from pathlib import Path
from collections import Counter
from html import escape
import hashlib, json, platform, sys
ROOT=Path.cwd()
if not (ROOT/'src').is_dir(): ROOT=ROOT.parent
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, Image as DisplayImage

df=pd.read_parquet(ROOT/'data/processed/imdb_split.parquet',columns=['split','label','raw','id'])
assert len(df)==50000 and not df.raw.isna().any()
counts=df.groupby(['split','label']).size().unstack()
assert counts.to_dict()=={0:{'test':12500,'train':11250,'val':1250},1:{'test':12500,'train':11250,'val':1250}}
display(counts.rename(columns={0:'负面 (0)',1:'正面 (1)'}))
print('原始字符长度：中位数',int(df.raw.str.len().median()),'；最大',int(df.raw.str.len().max()))
print('样例标识（不含标签）：',df.id.iloc[0])
'''),
        md('''## 2　隔离与对齐：实验 1 不是“模型加词向量”的保证

### 2.1　先排除数据泄漏

- 数据校验器发现 IMDB 原始语料有完全相同但分属两个数据集的评论。**本实验不从测试集向训练集搬移数据**：先固定上述三份集合，再只在训练模型内部做对照。这是保守的协议；剩余近似重复和风格差异仍可能让测试分数偏乐观。
- `word2vec_tokenize` 承接本次任务的词元规则：正则抽取 `[a-z0-9]+`。明确写出的否定形式如 `not` 是可编码词元；普通空格仅决定断开。这里的处理**不等于**能理解所有反讽、条件句与否定语义。
- 编码长度上限 280 词元；只保留词频不低于 3 的词；取频数从高到低的 29,998 个词，前两位固定为 PAD/UNK，共 30,000 行。**验证与测试不参与词表拟合**；UNK 数量随之产生。词频和词表均由训练语料计算，不借用 Word2Vec 的排名。

### 2.2　核心修复：不能误把上下文矩阵或别的词号当作静态词向量

最初把独立上下文矩阵当作分类输入，又与原词表不一致，两边存在错位与不可比。现在两件事分别处理：

1. **同一 ID 表**：SGNS 读取共享词元 ID，保存每行词的字符串和序号；下游从同一列表构建词向量索引和训练序列。用哈希锁定词表与本次结果版本。
2. **同一对照口径**：SGNS 的 W（输入词向量）在训练后直接进入分类器，不再使用独立 C。模型不是逐词预测分类，而是先取非 PAD/UNK 词向量的平均。分类头的热训练期间，词向量不更新。
3. **对旧数据隔离**：旧的词向量维度、排序和与分类头的配对没有通过一致性审查。旧指标仍保留在历史目录，**不进入最终表**；失效缓存不覆盖；新版结果使用 `v2` 前缀和明确检查点。

本地 Word2Vec 从词字符串找回 29,727 行，保留其原始 100 维；新增词、PAD、UNK 为固定零向量。它形成于本次共享词表之前，所以不能断言它当初完全未接触任何来自官方测试的文字；它是相对参考，不是完全无泄漏的独立 gold。词向量的分布、词频抽样和样本级去重审计都有来源约束。
'''),
        code('''vocab_path=ROOT/'artifacts/v2/shared_vocabulary.json'
vocab=json.loads(vocab_path.read_text(encoding='utf-8'))
assert vocab['version']=='v2' and len(vocab['words'])==30000
assert vocab['words'][:2]==['<pad>','<unk>'] and vocab['fit_docs']==22500 and vocab['fit_tokens']==5172932
assert vocab['fit_counts'][:2]==[0,0]
print('词表词元 (token) 数:',len(vocab['words']),'；训练拟合词元位置:',vocab['fit_docs'])
print('共享词表 SHA-256:',hashlib.sha256(vocab_path.read_bytes()).hexdigest()[:16])
print('最高频 15 词：',vocab['words'][2:17])
'''),
        md('''## 3　选做主体：两种自训练 SGNS 配置

SGNS 意为 **Skip-gram with Negative Sampling**，教给模型“语料中邻近的词更应给出高分，采到的非邻近随机词给出低分”。对中心词 $w$ 与邻近词 $c$，正标签为 1；采到的 $k$ 个负样本 $\tilde c_j$ 标签为 0：

$$\\mathcal L= -\\log\\sigma(u_w^\\top v_c)-\\sum_{j=1}^k\\log\\sigma(-u_w^\\top v_{\\tilde c_j}).$$

- **相同材料与窗口**：22,500 篇训练评论，窗宽 5，均匀抽 1—5 的偏移；不跨文档连接；随机种子 2026；3 遍训练；稀疏输入词向量 W 和独立上下文矩阵 C 用稀疏 Adam；降学习率，底限 0.001。
- **可调的一个量**：负样本数 k=1 或 10，维度同为 32，W 的初始化相同。10 负样本每步比 1 负样本算更多二元决策，损失是“一个正例 + k 个负例”的和，**两组损失绝对值不直接可比**；判断效果看下游验证。
- **负抽样分布**：按训练词数计数的 3/4 次方概率。
- **轻量并不意味着证明**：3 遍与这个下游预算只回答本次可行性，未在多个预训练种子、全超参数网格和更强分类器里做收敛/显著性分析。

> 词表拟合和向量训练过程无需用标签决定更新方向；若用标签做情感词加权，须换一种标注，不属于这里的无监督向量基线。
'''),
        code('''# 以下仅读取已训练、已审计的参数和指标，不在复开后重训。
report_dir=ROOT/'artifacts/v2/report'
def getjson(p): return json.loads(Path(p).read_text(encoding='utf-8'))
training=[]
for k in ['d1','d10']:
 z=np.load(ROOT/f'artifacts/v2/clean_s1_sgns_{k}_k32.npz',allow_pickle=False)
 assert z['sgns'].shape==(30000,32) and np.isfinite(z['sgns']).all()
 assert z['words'].tolist()==vocab['words'] and np.array_equal(z['word_ids'],np.arange(30000))
 assert np.array_equal(z['norms'],np.linalg.norm(z['sgns'],axis=1))
 for e in getjson(ROOT/f'artifacts/v2/clean_s1_sgns_{k}_k32.json')['history']:
  training.append(dict(配置=k,轮次=e['epoch'],损失=e['loss'],正例分数=e['positive_score'],负例分数=e['negative_score']))
print('两个 SGNS 的实际初始化为同一种子；下表为每 64 步采样的训练日志。')
display(pd.DataFrame(training).tail(8))
'''),
        md('''## 4　分类器、指标与测试隔离

所有对照组共享：**非 PAD/UNK 词向量求平均 → 线性降维至 32 → GELU → Dropout(0.1) → 线性二分类 logit**。没有把每个 token 的情感标签喂给分类头。

- 用训练集 22,500 篇做 AdamW 更新（学习率 0.003、权重衰减0.005、批大小64、最多3轮、每轮352步）；嵌入矩阵 `requires_grad=False`。验证集选宏 F1 优先、同分看 ROC-AUC 的检查点，不因测试分数改变选择或阈值。
- 随机特征的输入差异也包括尺度：两组在本次预设 σ=0.50/1.00 下对照，不是调参；SGNS 与本地 W2V 不缩放到随机分布。比较的是“采用哪组权重去下游”，而不是完整控制所有数值分布。
- 分类头参数量 $d\\times32+32+33=32d+65$；32维训练2,163，100维3,265，其余矩阵/样本长度相同；模型总参数量中静态词表占主导。这不是嵌入模型所训练参数量的对照。
- 在测试集报告准确率、宏 F1、ROC-AUC；Sigmoid 概率在 0.5 判定正面。只保存检查点序号选出的那份预测，评分与独立复算结果一致。
'''),
        code('''results=getjson(ROOT/'artifacts/v2/final_comparison.json')
labels_track=pd.read_parquet(ROOT/'data/processed/imdb_split.parquet',columns=['split','label'])
y_test=labels_track.loc[labels_track['split']=='test','label'].to_numpy()
assert len(y_test)==25000 and labels_track.loc[labels_track['split']=='train','label'].value_counts().to_dict()=={0:11250,1:11250}
from sklearn.metrics import accuracy_score,f1_score,roc_auc_score,confusion_matrix
rows=[]; test_probs={}
for r in results:
 key=r['key']; a=getjson(report_dir/f'{key}.json'); p=np.load(report_dir/f'{key}_test_predictions.npz')
 probs=p['probs']; assert np.array_equal(p['labels'],y_test) and np.isfinite(probs).all() and len(probs)==25000
 acc=accuracy_score(y_test,probs>=0.5); f1=f1_score(y_test,probs>=0.5,average='macro'); auc=roc_auc_score(y_test,probs)
 assert np.isclose(acc,a['test']['accuracy']) and np.isclose(f1,a['test']['macro_f1']) and np.isclose(auc,a['test']['roc_auc'])
 assert a['epochs_run']==3 and a['embedding_trainable'] is False and a['best_epoch']==r['selected_epoch']
 rows.append({'表示':r['label'],'最佳轮':r['selected_epoch'],'验证/测试准确率':f"{r['validation']['accuracy']:.2%} / {acc:.2%}",'测试宏F1':f'{f1:.4f}','测试AUC':f'{auc:.4f}'})
 test_probs[key]=probs
summary=pd.DataFrame(rows); display(summary)
'''),
        code('''display(DisplayImage(filename=str(ROOT/'results/figures/v2/test_accuracy.png'),width=960))
display(DisplayImage(filename=str(ROOT/'results/figures/v2/training_curves.png'),width=960))
'''),
        md('''读懂这两张图的方法：

1. 本地 Word2Vec 100 维在本组最高。SGNS 两组低于随机对照，不能写成“Word2Vec 带来显著提升”。
2. 随 k=1→10，下游宏 F1也下降（单种子）；损失项数和优化难度改变了。这个观测不证明更大的 k 在所有数据上都差。
3. 训练损失均下降，验证准确率不必然同向上升。冻结表示的分类头先有可用性，但有上限；表现差异包含可行性与权重质量的混合，不能简单解读为纯单词相似度分数。
'''),
        code('''from sklearn.metrics import matthews_corrcoef
conf=[]; errors=[]
for r in results:
 key=r['key']; pred=(test_probs[key]>=.5).astype(int); a=getjson(report_dir/f'{key}.json'); p=test_probs[key]
 conf.append(dict(表示=r['label'],TN=int(((y_test==0)&(pred==0)).sum()),FP=int(((y_test==0)&(pred==1)).sum()),FN=int(((y_test==1)&(pred==0)).sum()),TP=int(((y_test==1)&(pred==1)).sum()),MCC=round(matthews_corrcoef(y_test,pred),4)))
 if key=='clean_s1_d1_k32': errors.append((key,p))
display(pd.DataFrame(conf))
key,p=errors[0]
choice=np.r_[np.argsort(np.abs(p-.5))[:3],np.argsort(p)[:2],np.argsort(p)[-2:]]
excerpt={str(i):('…'+df.loc[i,'raw'][:300]+'…' if len(df.loc[i,'raw'])>300 else df.loc[i,'raw']) for i in choice}
print('选择的是低置信、极端概率实例作为示例，不据此外推总体错误率。')
display(pd.DataFrame([dict(编号=int(i),真实标签=int(y_test[i]),SGNS概率=round(float(p[i]),4),节选=excerpt[str(i)]) for i in choice]))
'''),
        md('''## 5　语义近邻：可观察，但不要从词邻立即推断二分类因果

用余弦相似度查询训练向量中常见的词（PAD、UNK 和词本身先排除）。例子帮助理解坐标为何长得高或低，不构成完整的语义类比测试。
'''),
        code('''neighbors=getjson(ROOT/'artifacts/v2/neighbor_examples.json')
for n in neighbors:
 display(Markdown('### '+n['representation']))
 display(pd.DataFrame([{'查询词':q,'最近 3 个词（余弦）':'、'.join(f"{s['word']} ({s['similarity']:.3f})" for s in v[:3])} for q,v in n['examples'].items()]))
'''),
        md('''- d=1 下 *good* 的最近词为 *beauty / given / reel*，也出现接近的上下文词而非同义词；*funny* 最近是 *careful / agree / everybody*。这种结果只能作为有限的局部语义例子，不能宣称它学好了反义词/同义词或自动过滤影片名与演员名。
- 因此仍保持“近邻可视化 + 下游一致对照”，而不是从“某些词看起来接近”推出模型情感识别很好。未给两个模型计算词类比、同义词集召回或人工标注全量偏好。
'''),
        md('''## 6　一处错误案例的深入阅读（SGNS，k=1）

下一段读取的是第三节所选检查点固定的测试预测，“误判”指由错误标签、评论原文和个体判断组成的案例核验。这里的样例可能是有意保留意见、混合评价或需要上下文；概率接近 0.5 是分类器不确定，不证明标注错误。对每条应回到原文和证据证据边界，不把拼写到词表的随机 OOV 当作全部成因。
'''),
        code('''# 三个接近0.5的实例可能被正确分类，另加两个低概率与两个高概率例，逐条人工核查原文。
for i in choice:
 text=df.loc[i,'raw'];text=text.replace("<br />",chr(10)).replace("<br>",chr(10)).replace(chr(92)+chr(39),"&#39;")
 print(f"真实={int(y_test[i])}；预测概率={p[i]:.4f}；篇 id={df.loc[i,'id']}（不是数据集中的全局唯一键）")
 print(text)
 print('—'*32)
'''),
        md('''**报告里的三条具体范例如下（当前分析文本示例）：**

1. **拒绝按关键词替换结论**：好词出现不等于全片好；例如“很有潜力却糟糕”式评价，含强烈否定、相悖的总体倾向时，袋平均弱化了位置。只差某个情感词也不一定使结论改变。
2. **概念混合与范围**：对演员/音乐的称赞和对故事安排的否定并存，标签针对整体；平均法没有为各观点分配可解释的关系权重，可能只抓住占多数的情感词。
3. **口径与泛化**：短摘要与长评论同一上限，词表裁剪丢掉低词频的类型，且有些罕见错拼并未进入训练。**错误归因**需实际文本、标签和删词/缩短长度验证；本处不把某一种机制当作已被逐条标定的事实。

**可落地的改进顺序**：先保留原测试不变，在训练/验证集核查混淆与否定、上下文词现象；再用相同的两个种子验证更大下游预算或位置编码，最后再决定是否改嵌入。不要只对测试集中错误挑选超参数、手工规则或样本删除。
'''),
        md('''## 7　选做结论、复现路径与限制

| 检查 | 实际证据 |
|---|---|
| 5 组相同任务、三轮、真实更新 | 每轮同一批大小，保存 `history`；独立复算的准确率、宏F1、AUC与测试概率一致 |
| 错误路径未进入最终表 | 只纳入审计后五份模型；old_encoding/old_vector、初始化检查点以及0训练轮不纳入 |
| 可重做全实验 | 用单独的 `python -m src.clean_embeddings all --windows 1 10 --epochs 3 --budget 0` 明确写入正式 v2 实验，运行前备份；本笔记本默认仅验证与阅读。`benchmark` 会重用已审计版本，确实需要重训时请改独立输出目录并固定种子。 |
| 未做研究 | 未证明统计显著性、未调出最优超参数、未做多预训练 seed 的置信区间、未系统加控制负例、未训练新增强情感分类网络。 |

**后续建议**：保留两档负采样为前置对照；若要继续优化，把“随机/本地 W2V/SGNS”的统一协议作为基线，开发集试 TF-IDF + 正则化逻辑回归、TextCNN、BiLSTM 的上下文及预训练对照，再在测试集确定检查点。固定相同开发和评估口径比单看一个新数字更重要。
'''),
        code('''# 运行元数据与可搬运的显示校验（无需执行昂贵的全量训练）。
print('Python',platform.python_version(),'| numpy',np.__version__,'| pandas',pd.__version__)
print('核心路径:',ROOT/'artifacts/v2')
print('Jupyter 单元格：读取词表/预测/报告图表及文本样例；五组表示的参数和结果不会被重训覆盖。')
''')
    ]


def build_notebook(path=None):
    path = NB if path is None else Path(path)
    nb = new_notebook(cells=notebook_source(), metadata={
        'kernelspec': {'display_name': 'Python (IMDB Word2Vec)', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.13'},
        'workspace': {'root': str(ROOT)},
    })
    nbformat.validate(nb)
    nbformat.write(nb, path)
    return path


def execute_notebook(path=None, timeout=240):
    path = build_notebook(path)
    nb = nbformat.read(path, as_version=4)
    c = NotebookClient(nb, timeout=timeout, kernel_name='python3', resources={'metadata': {'path': str(path.parent)}}, allow_errors=False)
    before = ROOT.joinpath('artifacts/v2/final_comparison.json').stat().st_mtime_ns
    c.execute()
    assert before == ROOT.joinpath('artifacts/v2/final_comparison.json').stat().st_mtime_ns, 'Reproduction UI must be read-only'
    for cell in nb.cells:
        if cell.cell_type == 'code':
            assert cell.execution_count and not cell.get('outputs', []) == '', 'Code cell must have been evaluated'
            for o in cell.outputs:
                assert o.output_type != 'error', o
    nbformat.write(nb, path)
    return path


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['audit','notes','plots','notebook','execute']); a=parser.parse_args()
    if a.stage=='audit':audit()
    elif a.stage=='notes':research_notes()
    elif a.stage=='plots':make_plots(read(V2/'final_comparison.json'))
    elif a.stage=='notebook':build_notebook()
    elif a.stage=='execute':execute_notebook()
