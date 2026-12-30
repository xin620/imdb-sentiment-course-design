"""Generate concept diagrams for the defense guide (not experimental results)."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'figures' / 'defense'
OUT.mkdir(parents=True, exist_ok=True)

INK = '#182B3A'
TEAL = '#087F8C'
ORANGE = '#D96738'
MUTED = '#415C69'
PALE = '#F0F6F8'
PALEBLUE = '#E6F2F4'
PALEORANGE = '#FBEDE6'
BORDER = '#D2E0E5'
WHITE = '#FFFFFF'
plt.rcParams.update({
    'font.family': 'Microsoft YaHei',
    'axes.unicode_minus': False,
    'figure.facecolor': 'white',
})


def canvas(w=16, h=8.4, xlim=(0, 100), ylim=(0, 100)):
    fig, ax = plt.subplots(figsize=(w, h), dpi=180)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.axis('off')
    return fig, ax


def box(ax, x, y, w, h, title='', body='', fc=WHITE, ec=BORDER, lw=1.3,
        title_size=13, body_size=10.5, title_color=INK, body_color=MUTED,
        bold=True, radius=1.2, title_y=None, body_y=None, ha='center'):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={radius}',
                       linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    left = x + w / 2 if ha == 'center' else x + 2.0
    if title:
        ty = title_y if title_y is not None else y + h * .68
        ax.text(left, ty, title, ha=ha, va='center', fontsize=title_size,
                color=title_color, fontweight='bold' if bold else 'normal', zorder=3)
    if body:
        by = body_y if body_y is not None else y + h * .30
        ax.text(left, by, body, ha=ha, va='center', fontsize=body_size,
                color=body_color, linespacing=1.45, zorder=3)
    return p


def arrow(ax, a, b, color=MUTED, lw=2.0, rad=0.0, style='-|>', ms=16, ls='-'):
    ar = FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color,
                         linewidth=lw, linestyle=ls, connectionstyle=f'arc3,rad={rad}', zorder=1)
    ax.add_patch(ar)
    return ar


def label(ax, x, y, text, size=10, color=TEAL, weight='bold', ha='center', va='center'):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=color, fontweight=weight, zorder=4)


def fig_pipeline():
    fig, ax = canvas(16, 8.6)
    label(ax, 2, 96, '从数据到可复核结论：一条有边界的实验流程', 18, INK, ha='left')
    label(ax, 2, 91.8, '实线箭头表示主流程；选型只看验证集，测试集只在配置与检查点冻结后打开。', 10.5, MUTED, 'normal', ha='left')

    xs = [2, 22.7, 43.4, 64.1, 84.8]
    w = 17.2
    heads = ['① 固定数据', '② 构造表示', '③ 训练模型', '④ 选择与冻结', '⑤ 最终验收']
    accents = [TEAL, TEAL, INK, ORANGE, ORANGE]
    rows = [
        [('train  22,500', INK, 14, True),
         ('拟合词表 / TF-IDF / 自训练 SGNS', MUTED, 9.2, False),
         ('val  2,500', INK, 14, True),
         ('选择超参、学习率和检查点', MUTED, 9.2, False),
         ('test  25,000', INK, 14, True),
         ('锁存后只做一次最终验收', MUTED, 9.2, False)],
        [('TF-IDF 1–2 gram', INK, 13, True),
         ('稀疏词袋特征', MUTED, 9.3, False),
         ('共享词表 30,000', INK, 13, True),
         ('随机 100 维', MUTED, 9.5, False),
         ('本地 Word2Vec（仅诊断）', MUTED, 9.5, False),
         ('训练语料自训练 SGNS', TEAL, 9.5, True)],
        [('TF-IDF + 逻辑回归', INK, 12.5, True),
         ('8 个配置 × 3 个种子', MUTED, 9.3, False),
         ('TextCNN', INK, 13, True),
         ('3 / 4 / 5 窗口，各 64 个卷积核', MUTED, 9.3, False),
         ('BiLSTM + 加性注意力', INK, 12.5, True),
         ('双向各 64 维，单层', MUTED, 9.3, False)],
        [('逻辑回归', INK, 12.5, True),
         ('按 val 宏 F1 选 gram/C', MUTED, 9.3, False),
         ('在 train + val 上重拟合', ORANGE, 9.7, True),
         ('神经网络', INK, 12.5, True),
         ('按 val 宏 F1 选检查点', MUTED, 9.3, False),
         ('权重与配置从此只读', ORANGE, 9.7, True)],
        [('固定阈值 0.5', INK, 13, True),
         ('Acc · 宏 F1 · ROC-AUC · LogLoss', MUTED, 9.0, False),
         ('每行概率与原始标签留存', MUTED, 9.3, False),
         ('Audit + Notebook + 报告', TEAL, 9.6, True),
         ('证据能回到同一行评论', MUTED, 9.3, False)],
    ]
    top, bottom = 86.5, 18.0
    for i, x in enumerate(xs):
        box(ax, x, bottom, w, top - bottom, fc=WHITE, ec=BORDER, lw=1.4, radius=1.4)
        ax.add_patch(Rectangle((x, top - 6.8), w, 6.8, facecolor=accents[i], edgecolor='none', zorder=3))
        # Cover the rounded corners of the header with a lighter rounded header card.
        box(ax, x, top - 7.9, w, 7.9, fc=accents[i], ec=accents[i], radius=1.3)
        label(ax, x + w / 2, top - 3.7, heads[i], 12.3, WHITE)
        ys = [top - 15.0, top - 23.0, top - 33.0, top - 41.5, top - 51.0, top - 59.0]
        # Content is positioned manually per card so the narrative stays readable.
        if i == 0:
            for yy, (txt, col) in zip([72.5, 63.0, 51.5, 44.5, 32.5, 25.5], [('train  22,500', INK), ('拟合词表、TF-IDF、自训练 SGNS', MUTED), ('val  2,500', INK), ('只用于超参 / 学习率 / 检查点', MUTED), ('test  25,000', INK), ('锁定后最终验收', MUTED)]):
                label(ax, x + w / 2, yy, txt, 11.2 if txt.split()[0] != '只用于' and '拟合' not in txt and '锁定' not in txt else 8.9, col, 'bold' if txt.split()[0] in ('train','val','test') else 'normal')
        elif i == 1:
            for yy, txt, fs, col, wt in [(72, 'TF-IDF 1–2 gram', 12.5, INK, 'bold'), (65.0, '稀疏词袋特征', 9.2, MUTED, 'normal'), (54, '共享词表 30,000', 12.5, INK, 'bold'), (46.5, '随机词向量 100 维', 9.5, MUTED, 'normal'), (39.8, '本地 Word2Vec 100 维（仅诊断）', 8.9, MUTED, 'normal'), (31.2, '自训练 SGNS 100 维', 10.0, TEAL, 'bold')]:
                label(ax, x + w / 2, yy, txt, fs, col, wt)
            label(ax, x + w / 2, 24.8, '同词表 · 同维度 · 不更新', 8.8, TEAL, 'normal')
        elif i == 2:
            for yy, txt, fs, col, wt in [(73, 'TF-IDF + 逻辑回归', 11.7, INK, 'bold'), (66.0, '8 个配置 × 3 个种子', 9.2, MUTED, 'normal'), (54.5, 'TextCNN', 13, INK, 'bold'), (47.5, '3 / 4 / 5 窗口，各 64 核', 9.0, MUTED, 'normal'), (36.5, 'BiLSTM + 加性注意力', 11.6, INK, 'bold'), (29.5, '单层双向，各 64 维', 9.2, MUTED, 'normal'), (22.3, '随机 / w2v / SGNS', 8.8, TEAL, 'normal')]:
                label(ax, x + w / 2, yy, txt, fs, col, wt)
        elif i == 3:
            for yy, txt, fs, col, wt in [(74, '逻辑回归', 12.3, INK, 'bold'), (67.0, 'val 宏 F1 选 gram / C', 8.9, MUTED, 'normal'), (57.8, 'train + val 重拟合', 10.5, ORANGE, 'bold'), (46.0, '神经网络', 12.3, INK, 'bold'), (38.7, 'val 宏 F1 选检查点', 9.0, MUTED, 'normal'), (30.0, '权重与配置已冻结', 10.2, ORANGE, 'bold')]:
                label(ax, x + w / 2, yy, txt, fs, col, wt)
            label(ax, x + w / 2, 22.0, 'test 不参与以上任何一步', 8.8, TEAL, 'normal')
        else:
            for yy, txt, fs, col, wt in [(73, '固定阈值 0.5', 12.5, INK, 'bold'), (65.5, 'Acc · 宏 F1 · ROC-AUC', 8.8, MUTED, 'normal'), (58.5, 'LogLoss', 8.8, MUTED, 'normal'), (48.0, '每行概率与标签', 10.0, INK, 'bold'), (41.3, 'Audit + Notebook', 9.0, MUTED, 'normal'), (32.5, '报告、图表、结论', 10.0, TEAL, 'bold'), (25.3, '都可回到同一测试行', 8.8, MUTED, 'normal')]:
                label(ax, x + w / 2, yy, txt, fs, col, wt)

    for i in range(4):
        mid_y = (top + bottom) / 2
        arrow(ax, (xs[i] + w + .5, mid_y - 5), (xs[i + 1] - .6, mid_y - 5), color=TEAL if i < 2 else (ORANGE if i == 2 else INK), lw=2.2, ms=14, rad=0)
    # Explicit selection feedback: only validation returns to the model-selection gate.
    box(ax, 2, 4.2, 34, 9.0, fc=PALEBLUE, ec='none')
    label(ax, 4.2, 10.4, '选择反馈', 8.6, TEAL, ha='left')
    label(ax, 4.2, 6.6, 'val → 超参 / 学习率 / 检查点；test 不回流', 9.3, INK, 'normal', ha='left')
    box(ax, 38.5, 4.2, 32, 9.0, fc=PALE, ec='none')
    label(ax, 40.8, 10.4, '最终证据', 8.6, TEAL, ha='left')
    label(ax, 40.8, 6.6, '同一批预测数组 → 指标、图表、报告、Notebook', 9.1, INK, 'normal', ha='left')
    box(ax, 73, 4.2, 25, 9.0, fc=PALEORANGE, ec='none')
    label(ax, 75.2, 10.4, '诚实边界', 8.6, ORANGE, ha='left')
    label(ax, 75.2, 6.6, '负结果保留；不因 test 调参', 9.1, INK, 'normal', ha='left')
    path = OUT / 'pipeline.png'
    fig.savefig(path, bbox_inches='tight', pad_inches=.12, facecolor='white')
    plt.close(fig)
    return path


def fig_cnn():
    fig, ax = canvas(16, 8.0)
    label(ax, 2, 96, 'TextCNN：三路卷积 + 全局最大池化', 18, INK, ha='left')
    label(ax, 2, 91.3, '冻结查表；每个卷积窗口各自找最强响应，最后拼成 192 维句子向量。', 10.5, MUTED, 'normal', ha='left')
    # input and embedding
    box(ax, 2, 46, 13, 22, '评论文本', 'token ids\n[batch, L]\nL ≤ 280', fc=PALE, ec=BORDER, title_size=13, body_size=9.8)
    arrow(ax, (15.3, 57), (19.2, 57))
    box(ax, 19.5, 42, 16, 30, 'Embedding 查表', '30,000 × 100\n冻结，requires_grad=False\n词向量不随任务更新', fc=PALEBLUE, ec=TEAL, title_size=13, body_size=9.6)
    # conv branches
    branches = [
        (67.0, '卷积窗口 k = 3', 'Conv1d(100 → 64)', 'padding = 1', '#0D7F8C'),
        (54.0, '卷积窗口 k = 4', 'Conv1d(100 → 64)', 'padding = 2', '#18566F'),
        (41.0, '卷积窗口 k = 5', 'Conv1d(100 → 64)', 'padding = 2', '#D96738'),
    ]
    for yy, a, b, c, col in branches:
        box(ax, 40.2, yy - 4.0, 16.8, 10.6, a, f'{b}\n{c}', fc=WHITE, ec=col, lw=1.6, title_size=11.4, body_size=8.8, title_color=INK)
        arrow(ax, (35.8, 57), (39.8, yy + 1.4), color=col, lw=1.7, rad=0.0)
        arrow(ax, (57.3, yy + 1.3), (61.0, yy + 1.3), color=col, lw=1.7)
        box(ax, 61.3, yy - 4.0, 17.2, 10.6, 'ReLU → 最大池化', '64 个特征通道 × 1\n每个通道取全句最大响应', fc=PALE, ec=col, lw=1.1, title_size=10.4, body_size=8.7)
        arrow(ax, (78.8, yy + 1.3), (82.0, 57), color=col, lw=1.7, rad=0.0)
    box(ax, 82.3, 44.0, 15.0, 26.0, '拼接 → 分类', 'concat: 64×3 = 192\nDropout 0.3\nLinear 192 → 1\n输出 logit；sigmoid 得概率', fc=PALEBLUE, ec=TEAL, lw=1.6, title_size=12.5, body_size=9.1)
    label(ax, 89.8, 38.4, 'p = P(正面 | 文本)', 10.5, TEAL)
    label(ax, 89.8, 33.2, '阈值固定 0.5；训练用\nBCEWithLogitsLoss', 8.8, MUTED, 'normal')
    # parameter line and formula
    box(ax, 2, 5, 95.3, 22, fc=PALE, ec='none')
    label(ax, 5, 21.5, '形状与参数', 10, TEAL, ha='left')
    label(ax, 5, 14.3, '输入 [B,L] → 查表后 [B,L,100]；每个卷积核产生特征图；池化后每路 64 维，拼接 192 维。', 10.1, INK, 'normal', ha='left')
    label(ax, 5, 8.4, '可训练参数：77,185（三路卷积 76,992 + 分类头 193）  ·  冻结词向量参数：3,000,000  ·  词表：30,000', 9.6, MUTED, 'normal', ha='left')
    path = OUT / 'textcnn.png'
    fig.savefig(path, bbox_inches='tight', pad_inches=.12, facecolor='white')
    plt.close(fig)
    return path


def fig_bilstm():
    fig, ax = canvas(16, 8.6)
    label(ax, 2, 96, 'BiLSTM + 加性注意力池化：给有效 token 加权', 18, INK, ha='left')
    label(ax, 2, 91.4, '单层双向 LSTM 得到每个位置的上下文向量，再用一个可学习的注意力头汇聚为句子向量。', 10.3, MUTED, 'normal', ha='left')
    box(ax, 2, 67, 13.5, 15, 'token ids', '[B, L]\nL ≤ 220', fc=PALE, ec=BORDER, title_size=12.4, body_size=9.4)
    arrow(ax, (15.7, 74.5), (19.0, 74.5))
    box(ax, 19.3, 64, 15.3, 21, 'Embedding', '30,000 × 100\n冻结查表', fc=PALEBLUE, ec=TEAL, title_size=12.5, body_size=9.6)
    arrow(ax, (34.8, 75.5), (39.6, 81.2), rad=-.1)
    arrow(ax, (34.8, 73.5), (39.6, 59.8), rad=.1)
    # BiLSTM blocks
    box(ax, 39.9, 75.7, 24.3, 13.2, '前向 LSTM → 64 维', '按 t = 1 … L 读取上下文', fc=WHITE, ec=TEAL, lw=1.6, title_size=11.8, body_size=8.8)
    box(ax, 39.9, 54.3, 24.3, 13.2, '后向 LSTM → 64 维', '按 t = L … 1 读取上下文', fc=WHITE, ec='#18566F', lw=1.6, title_size=11.8, body_size=8.8)
    arrow(ax, (64.4, 82.3), (69.6, 76.0), rad=-.05)
    arrow(ax, (64.4, 60.9), (69.6, 68.0), rad=.05)
    box(ax, 69.9, 65.0, 15.3, 16.5, '拼接 h_t', '[128 维]\n每 token 的\n上下文表示', fc=PALEBLUE, ec=TEAL, title_size=12.0, body_size=9.0)
    # attention branch
    arrow(ax, (82.0, 64.7), (82.0, 50.8), color=ORANGE, lw=1.8)
    box(ax, 61.8, 34.5, 36.8, 15.5, '注意力打分  e_t = w^T h_t + b', 'Linear(128 → 1)  →  有效 token 做 masked softmax  →  α_t', fc=WHITE, ec=ORANGE, lw=1.6, title_size=11.8, body_size=9.2)
    box(ax, 23.0, 34.5, 35.0, 15.5, '掩码（mask）', 'PAD 位置 e_t ← −1e9，因此其权重为 0\n只对真实 token 加权；不对单个 token 作因果断言', fc=PALE, ec=BORDER, title_size=11.4, body_size=8.7)
    arrow(ax, (61.4, 42.2), (58.3, 42.2), color=MUTED, lw=1.2, style='-')
    arrow(ax, (80.2, 34.2), (80.2, 27.4), color=ORANGE, lw=1.8)
    box(ax, 52.5, 6.5, 44.8, 20.0, '加权求和 → 分类', 'c = Σ_t α_t h_t  （128 维）  →  Dropout 0.1  →  Linear 128 → 1  →  logit / sigmoid\np = P(正面 | 文本)     训练用 BCEWithLogitsLoss', fc=PALEBLUE, ec=TEAL, lw=1.6, title_size=11.7, body_size=9.2)
    arrow(ax, (69.6, 49.5), (69.6, 27.0), color=TEAL, lw=1.8, rad=0)
    label(ax, 4, 29.0, '形状：', 10, TEAL, ha='left')
    label(ax, 4, 23.0, 'input [B,L] → Emb [B,L,100]\n→ BiLSTM 输出 [B,L,128]\n→ α [B,L] → context [B,128]\n→ logit [B]', 8.9, MUTED, 'normal', ha='left')
    box(ax, 2, 5.0, 44.0, 17.0, fc=PALE, ec='none')
    label(ax, 4.2, 17.8, '为什么用注意力汇池？', 9.3, TEAL, ha='left')
    label(ax, 4.2, 11.2, '训练参数 85,250：双向 LSTM 84,992\n+ 注意力 129 + 分类头 129；词向量仍冻结。', 8.9, INK, 'normal', ha='left')
    path = OUT / 'bilstm_attention.png'
    fig.savefig(path, bbox_inches='tight', pad_inches=.12, facecolor='white')
    plt.close(fig)
    return path


def fig_sgns():
    fig, ax = canvas(16, 8.2)
    label(ax, 2, 96, '自训练 SGNS：只从 22,500 条训练评论学习共现', 18, INK, ha='left')
    label(ax, 2, 91.4, '不是“情感标签训练”，也不是全套 word2vec；这是一个固定小预算的自监督对照实现。', 10.3, MUTED, 'normal', ha='left')
    # center and contexts
    box(ax, 2, 59.0, 22.0, 20.0, '中心词 w_t', 'W 输入矩阵\n30,000 × 100\nSparseAdam 更新', fc=PALEBLUE, ec=TEAL, lw=1.6, title_size=12.2, body_size=9.0)
    box(ax, 2, 27.5, 22.0, 22.0, '上下文词 w_(t+δ)', 'δ ∈ {−5, …, −1, 1, …, 5}\n从训练评论采样\nC 输出矩阵 30,000×100', fc=PALE, ec=BORDER, lw=1.5, title_size=12.2, body_size=8.9)
    arrow(ax, (24.4, 69.0), (34.0, 61.5), color=TEAL, lw=2.0)
    arrow(ax, (24.4, 37.0), (34.0, 45.5), color=TEAL, lw=2.0)
    box(ax, 34.3, 44.0, 24.0, 20.0, '正样本得分', 's+ = W[w_t] · C[w_(t+δ)]', fc=WHITE, ec=TEAL, lw=1.8, title_size=12.0, body_size=10.3)
    # negatives
    box(ax, 34.3, 21.5, 24.0, 19.0, '5 个负样本', 'n_1 … n_5 从训练词频^0.75 采样\ns_j- = W[w_t] · C[n_j]', fc=PALEORANGE, ec=ORANGE, lw=1.5, title_size=11.8, body_size=9.0)
    arrow(ax, (58.7, 54.0), (64.0, 47.0), color=TEAL, lw=2.0)
    arrow(ax, (58.7, 28.0), (64.0, 38.0), color=ORANGE, lw=2.0)
    box(ax, 64.3, 26.0, 34.0, 29.0, 'SGNS 损失（每个有效正样本）', 'L = softplus(−s+)\n      + Σ_j=1..5 softplus(s_j-)\n\n目标：拉近中心词与真实上下文；\n      压低与随机负词的共现得分。', fc=PALEBLUE, ec=TEAL, lw=1.8, title_size=11.8, body_size=10.0)
    label(ax, 81.3, 20.2, '只反传梯度给 W 与 C', 9.6, ORANGE)
    # export path
    arrow(ax, (81.3, 25.5), (81.3, 14.2), color=TEAL, lw=2.0)
    box(ax, 64.3, 4.2, 34.0, 9.5, '导出：取 W 的词向量作为下游冻结输入', 'W 的行 0/1（PAD/UNK）置零；其余 29,998 行写入 SGNS 表', fc=PALE, ec=BORDER, lw=1.3, title_size=10.8, body_size=8.4)
    # left bottom facts
    box(ax, 2, 2.0, 58.0, 16.5, fc=PALE, ec='none')
    label(ax, 4.0, 16.2, '本实现的预算与口径', 9.6, TEAL, ha='left')
    label(ax, 4.0, 10.2, '3 epochs · 32 文档/步 · 2,112 步 · 39,260 个正样本对 · 5 个负样本/对\n每文档每步随机取 1 个中心词和 1 个非零位移；只用 train_words.json；约 9.5 秒（CPU）。', 8.9, INK, 'normal', ha='left')
    label(ax, 4.0, 4.8, '注意：只用于本课程的可控小实验，不把它当作完整 word2vec 复刻。', 8.5, ORANGE)
    path = OUT / 'sgns.png'
    fig.savefig(path, bbox_inches='tight', pad_inches=.12, facecolor='white')
    plt.close(fig)
    return path


if __name__ == '__main__':
    for fn in [fig_pipeline, fig_cnn, fig_bilstm, fig_sgns]:
        print(fn())
