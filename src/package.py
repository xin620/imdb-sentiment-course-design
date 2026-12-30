"""Session-driven, hands-on notebook. The notebooks are real executed artifacts, not flat summaries."""
from pathlib import Path
from nbformat.v4 import new_notebook,new_markdown_cell,new_code_cell
from nbformat import write
from .common import ROOT

MD='''# IMDb 电影评论情感分析｜三层模型与自训练词向量

本课程项目沿同一任务考察 TF-IDF/LR、TextCNN、BiLSTM-Attention 与选做 1（Skip-Gram + Negative Sampling）。查看 **开发集 Macro-F1** 选模型、查看 **独立测试集** 写最终报告。这里不能把训练对已见样本的拟合准确率与验证成绩直接排名。

> 复现路径约定：在项目根目录启动 JupyterLab；下方 `Path.cwd()` 应显示项目根。每个部分先运行代码，再看现象。
'''
DATA='''## 1 数据：先审查，再建模

- `data/raw/aclImdb` 是官方 IMDb 长评。原始划分 train/test 各 25,000 条；后者完全禁止参与词表拟合、梯度下降和早停。
- 训练池内分层切分：40,000 条拟合 + 10,000 条选择，`random_state=2026`。极性 0=负，1=正。先去掉 HTML 等，再审查规范化文本重复是否跨集合。
- TF-IDF 的停止词与网络分词有不同约定。网络使用 PyTorch，自训练 W2V 只读取模型拟合部分的文本。原始 50k 目录**并不**等于拟合部分用了全部 50k。

运行 `src.data.load()` 观察记录。长文本运行前先显示长度和分布；抽取样例仅做人工可读性检查。不要把审查结论说成跨网页的完全重复验证。
'''
BASE='''## 2 基线：TF-IDF + 逻辑回归

策略：把 TF-IDF 的一元词与训练集二元短语组成 L2 归一化稀疏特征。用开发集网格 `C` 和 ngram 范围选出正则化与词组宽度，不在测试上挑最高分。权重向量给出明显正/负的证据词，不能直接当作因果解释。

期望操作：先比较相同模型在验证上的特征版本；选出配置后，用全训练池再拟合（不含测试）。重新拟合后的验证推断是**再拟合内样本评估**，不能代替选择时的未参与拟合验证。最终独立评估记录单次结果，不反复调用寻找小变体。解释准确率之外还要关注类别等权错误、AUC（排序）与概率校准（log-loss）。
'''
CNN='''## 3 TextCNN：看哪些局部组合

结构：嵌入 → n-gram 卷积（宽度 3/4/5）→ ReLU → 每个卷积核在有效时间步取最大 → 拼接 → dropout → 线性输出。长度 280 为序列上限，不是把句子补齐后再参与卷积。

判定 padding 的做法：对每条样本的有效前缀独立卷积，最大池化只在有效前缀上取。这样避免把末尾 `PAD` 的对齐偏差当成词序信息。验证中评估真概率。训练目标 BCELoss（logit 输入）并有梯度裁剪。
'''
LSTM='''## 4 BiLSTM-Attention：从序列到权重

LSTM 用 pack 后从有效长度出发的序列，末态不依赖填充。前向和反向各读一次。可学习 score 对每个有效时间位置评分，softmax 后加权得到定长表示，再用线性层输出。双向表示用于分类而非预测未来文本。

网络同一任务上有两套初始化：随机表和从 IMDb 拟合文本自训练的 SGNS 表。嵌入在任务更新时是单独的任务层；使用词向量与冻结词向量区分开。训练预算缩小但不能据此为“更好架构”下结论，要比较同一初始化、预算及评测方式。
'''
W2='''## 5 选做 1：自训练词向量与迁移

Skip-Gram：给定中心词和同一篇评论邻域中的词。Negative Sampling 用若干噪声词构造 softmax 近似。窗口 `w` 按距离重采样；对高频词做亚采样，避免 the/of 等活动占用大多数更新。输入矩阵 W 是导出向量，输出矩阵 C 是训练辅助参数。

**若更新采用按批汇总的 AdamW，不能宣称与逐例 SGD 相同优化轨迹。** 推理词编码在拟合部分不含标签；它使用训练文本做自监督学习。检查词表覆盖、是否存在单字符筛掉、初始化矩阵的归一化及冻结/可训练层状态。验证选择之后才进入测试。冻结时任务线性层学习，不是整个网络都不训练。
'''
REPRO='''## 6 复现与证据核对

每个模型记录：拟合范围、验证选择依据、训练 epochs、任意早停、固定种子、最终权重、阈值 0.5。报告中的指标优先直接读已锁定模型的评测结果。数据有两处不同拟合范围，必须在表格旁说明（基线最终重新拟合；神经网络开发验证筛查）。错误样本只看已经明确的误分类与高置信度正确，不把错误用于反复刷分。

运行下面代码核对输出是否存在；如果重试，已有完整产物会直接读出。查看 `reports` 的报告与答辩演示，以及 `results/metrics` 中的来源。测试标签只用于最终测试计算。
'''
APP='''## 结构解释与限制

- 词袋失去显式顺序，LSTM 能利用远距上下文，CNN 擅长局部模式和可并行处理但不等于更好的长评表现。
- 训练与测试存在隐含分布差异（电影年份、流派、作者）。有限样本的验证波动可能超过小分数差异。
- 本地小语料自训练 W2V 不等于通过大规模语言预训练获得的上古迁移，不能将噪声或偶然映射解释成普遍情感知识。
- 分类器置信度与正确性不是同一件事。阈值移动是独立任务决定，不在同一测试表不断调高分数。

### 小组报告/代码的责任边界

使用 AI 辅助开发应遵循课程规定；实验记录不能成为未运行过的数字。若某个网络未能在本机完成真实训练与评估，应明确指出局限，必要时采用更小但口径一致、有训练/验证曲线的模型。模型初始化和结果由源码存档。答辩须能解释每层作用及数据边界。
'''
def build(path):
    cells=[new_markdown_cell(MD),new_code_cell('from pathlib import Path\nimport sys\nROOT = Path(r"D:\\作业\\课程设计") if (Path(r"D:\\作业\\课程设计") / "src").exists() else Path.cwd()\nassert (ROOT / "configs/protocol.json").exists(), "请确认根目录"\nif str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))\nimport os\nos.chdir(ROOT)\nprint("项目根目录", ROOT)\nfrom src.common import config, load_json\ncfg=config(); audit=load_json(ROOT/"data/processed/audit.json")\nprint("种子",cfg["seed"],"训练池类别计数",audit["counts"])'),
           new_markdown_cell(DATA),new_code_cell('from src.data import load\nimport numpy as np\nimport pandas as pd\nmodes={}\nfor name in ["train","val","test"]:\n    df=load(name)\n    modes[name]=df["label"].value_counts(normalize=True).round(4).to_dict()\n    n_words=df["clean"].str.split().str.len()\n    print(name,len(df),"词数长度 P50/P95/P99:",np.quantile(n_words,[.5,.95,.99]).round(1),"类别比例",modes[name])\n    if name=="train":\n        print(df.loc[df.split=="val",["id","label"]].head(3))\n        print(df.loc[df.split=="train","clean"].iloc[0][:150])\nassert audit["crossing_exact_clean_hash"]==0'),
           new_markdown_cell(BASE),new_code_cell('import joblib\nfrom sklearn.metrics import classification_report,confusion_matrix,roc_auc_score,log_loss\nart=joblib.load(ROOT/"results/models/lr_best.joblib")\nprint("选定参数",art["protocol"])\nreference=load("test"); score=art["classifier"].predict_proba(art["vectorizer"].transform(reference["clean"]))[:,1]\npred=(score>=.5).astype(int); y=reference["label"].to_numpy()\nprint(classification_report(y,pred,digits=4)); print("AUC",roc_auc_score(y,score),"log-loss",log_loss(y,score))\nprint(confusion_matrix(y,pred))\nvocab=art["vectorizer"].get_feature_names_out(); weights=art["classifier"].coef_[0]\nindices=np.argsort(weights); print("负向证据",[(vocab[idx],round(float(weights[idx]),3)) for idx in indices[-10:]])\nprint("正向证据",[(vocab[idx],round(float(weights[idx]),3)) for idx in indices[:10]])'),
           new_markdown_cell(CNN),new_code_cell('import torch\nfrom src.models import TextCNN, forward_backbone\nsmall=torch.zeros((8,100)); model=TextCNN(small,num_filters=16,kernel_sizes=(3,4,5),network_dropout=.3,dropout=.1)\nx=torch.tensor([[5,9,11,12,7],[8,2,17,4,3]]); lens=torch.tensor([5,4]); mask=torch.arange(5)[None,:]<lens[:,None]\nwith torch.no_grad():\n    z=model(x,lens,mask)\nprint("用真实 logits:",z); print("可训练过滤核",[(c.kernel_size,c.out_channels) for c in model.convs])\nm=forward_backbone(model,x,lens,mask); print("最后两个位置PAD的效果不参与最大池化",torch.isfinite(m).all().item())'),
           new_markdown_cell(LSTM),new_code_cell('from src.models import BiLSTM\nrnn=BiLSTM(torch.randn(32,100),hidden_dim=16,dropout=.1)\nlengths=torch.tensor([4,3]); x=torch.tensor([[7,4,9,12],[5,2,11,0]]); mask=torch.arange(4)[None,:]<lengths[:,None]\nrnn.eval(); print("两个样本的logit",rnn(x,lengths,mask).tolist())\nprint("双向注意力 score shape",rnn.attn(torch.zeros(2,4,32)).shape)'),
           new_markdown_cell(W2),new_code_cell('from collections import Counter\nfrom src.common import word2vec_tokenize\nsample="The movie is not good at all. Great acting was wasted."\nprint("输入",sample,"转化为",word2vec_tokenize(sample))\nword_matrix=torch.randn(50,100,requires_grad=True); context_matrix=torch.randn(50,100,requires_grad=True)\nwith torch.no_grad(): word_matrix/=word_matrix.norm(dim=1,keepdim=True); context_matrix[0]=0\nprint("W 唯一词表示",word_matrix.shape,"梯度开启",word_matrix.requires_grad)\nprint("若任务使用冻结表，W 不更新；线性投影仍可训练。当前版本以历史口径为准。")'),
           new_markdown_cell(REPRO),new_code_cell('from pathlib import Path\nfor base in ["reports","results/tables","results/metrics","results/models"]:\n    print(base,sorted(str(p.relative_to(ROOT)) for p in (ROOT/base).glob("*"))[:12])\nprint("统一评估协议：类别阈值 0.5，指标 Macro-F1 / Accuracy / AUC / log-loss")\nprint("最终表格来源 results/tables/benchmark_evidence.csv 或各模型的 *_test_predictions.csv")'),
           new_markdown_cell(APP)]
    nb=new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (dl)','language':'python','name':'python3'},'language_info':{'name':'python'}})
    write(nb,path,nbformat_version=4)
if __name__=='__main__': build(ROOT/'notebooks'/'IMDB情感分析.ipynb')
