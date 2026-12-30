# IMDB 电影评论情感分类 · NLP 课程设计

本项目完成英文影评的二分类情感分析（负面 `0` / 正面 `1`），采用官方 IMDb 评论的固定划分，包含数据检查、TF-IDF 强基线、两种神经网络、自训练 SGNS 词向量输入对照，以及在 **JupyterLab** 中可查看和运行的已执行 Notebook。当前最终产物为 `v3`。

**公开 GitHub 仓库**：[xin620/imdb-sentiment-course-design](https://github.com/xin620/imdb-sentiment-course-design)

## 先看这些

| 交付物 | 说明 |
| --- | --- |
| [课程设计报告](reports/IMDB电影评论情感分类_课程设计报告.docx) | 任务与协议、方法、全部结果、误差分析、讨论、复现命令；附录含核心代码片段 |
| [答辩详解](reports/IMDB电影评论情感分类_答辩详解.docx) | 43 页答辩手册：项目全貌、实现与网络结构、逐段源码导读、讲稿、Q01–Q60 追问题库与检查清单；含 6 张配图与 36 张表 |
| [课程答辩 PPT](reports/IMDB电影评论情感分类_课程答辩.pptx) | 9 页答辩用幻灯片 |
| [完整复现 Notebook](notebooks/IMDB课程设计_完整复现.ipynb) | 已保存执行输出；数据形状、核心指标、混淆矩阵、unseen 切面、预测与文本样例 |
| [冻结结果总表](artifacts/v3/results.json) | 日志回归、4 组 TextCNN、4 组 BiLSTM 的验证与测试指标；机器可读 |
| [项目结构说明](STRUCTURE.md) | 目录、训练产物的组织方式与各项检查记录 |
| [选做 1 历史 Notebook](notebooks/选做1_Word2Vec词向量与情感分析.ipynb) | 旧版 32 维/词袋版本，保留作历史记录；不与 v3 的 100 维实验混用 |
| [AI 使用声明](AI_USE.md) | AI 辅助的范围、未由 AI 代替的部分与本人确认栏 |

## 结果速览

测试集为官方 `test` 的 25,000 条评论，阈值固定为 `0.5`。百分数保留两位，指标保留四位；结果来自 [artifacts/v3/results.json](artifacts/v3/results.json)。

| 模型与输入 | Test Acc | Macro-F1 | ROC-AUC |
| --- | ---: | ---: | ---: |
| TF-IDF (1–2 gram) + 逻辑回归 | 89.23% | 0.8923 | 0.9577 |
| TextCNN · 随机初始化 | 81.27% | 0.8126 | 0.8971 |
| BiLSTM · 随机初始化 | 69.71% | 0.6968 | 0.7682 |
| TextCNN · 本地历史 Word2Vec（仅诊断） | 81.10% | 0.8102 | 0.9025 |
| BiLSTM · 本地历史 Word2Vec（仅诊断） | 72.62% | 0.7257 | 0.8017 |
| TextCNN · 仅训练文本自训练 SGNS | 63.48% | 0.6279 | 0.7001 |
| BiLSTM · 仅训练文本自训练 SGNS | 57.99% | 0.5799 | 0.6114 |

**读表时必须注意的两处口径：**

1. **TF-IDF + LR 的最终模型在 `train + val`（25,000 条）上重新拟合。** 超参数先在 `train` 上选型、用 `val`（2,500 条）比较；锁定配置后，TF-IDF 向量器与分类器一起重拟合。最终模型在其验证子集上的 **99.60%** 是拟合内准确率，不是独立验证成绩；完整 25,000 条上的拟合内准确率为 **99.37%**。测试集未参与任何拟合或选型。
2. **本地历史 Word2Vec 不是隔离测试的输入对照。** 其元数据记录预训练语料为 50,000 行，包含 train、val 与 test 的文本；冻结嵌入后测试准确率较高不能当作干净的预训练收益，因此只列为诊断性参照。本轮自训练 SGNS **只读取 22,500 条训练原文**，才与随机初始化构成严格隔离的输入对照；它没有提高两个网络的表现，负结果原样保留。

## 数据与协议

- 数据源：[Stanford IMDB Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)（`aclImdb_v1`）。每篇是英文长影评，标签来自官方情感目录，不使用评分、投票等额外元信息。
- 固定划分文件：[imdb_split.parquet](data/processed/imdb_split.parquet)。
  - 官方 `test` 的 25,000 条只用于最终报告，不参与词表、向量、模型或超参数选择。
  - 原官方 `train` 25,000 条在本次流程中按分层固定划分为 `train` 22,500 与 `val` 2,500。
  - 深度网络与 SGNS 仅用 `train` 拟合、用 `val` 选检查点；TF-IDF + LR 的最终重拟合口径见上。
- 数据划分和原文存在重复文本；完整测试集作为主表（其中 315 条与其他测试行完全重复，123 条还出现在训练/验证池），另报告去掉跨集及测试内重复后其余 **24,685 条** 的 unseen 准确率。这是一项补充核对，不替换主测试集。
- 语义类别为负面 `0`、正面 `1`。评估指标为 Accuracy、Macro-F1、ROC-AUC，另有混淆矩阵和 Log-loss。所有报告表格使用固定 `0.5` 阈值。

## 方法与实现

- **TF-IDF + 逻辑回归**：仅在训练文本拟合词表和 TF-IDF；先统一转小写，正则保留词和词内撇号，再移除英语停用词；文档频率下限 2、上限比例 0.98，sublinear TF。网格为 1-gram 与 1–2 gram、C ∈ {0.5, 1, 2, 4}，逐配置用验证宏 F1 选型。最终配置为 1–2 gram、C = 4。
- **TextCNN**：冻结 100 维词向量，卷积核宽 3/4/5，每种 64 个过滤器，ReLU + 全局最大池化，Dropout 0.3。最大长度 280。
- **BiLSTM**：冻结 100 维词向量，单层双向 LSTM（每方向 64 维）；对有效 token 的 LSTM 输出做加性注意力加权池化（屏蔽 PAD，对有效位置做 softmax），Dropout 0.1。最大长度 220。
- **输入对照**：随机初始化、本地历史 Word2Vec、仅训练文本自训练的 100 维 SGNS。三者使用同一 30,000 词索引；每个“模型 × 输入”条件独立重训，词向量冻结，不反向传播。
- **训练与选择**：CPU、单线程、长度分桶；AdamW、梯度裁剪、最多 2 个 epoch；每个网络比较学习率 0.001 与 0.002，并用验证集选检查点。完整超参数、随机种子与逐轮日志在 `results/logs/` 和各检查点目录的 `training.json` 中。

## 环境与安装

已在 **Windows、Python 3.13、CPU-only PyTorch** 下验证。建议新建独立虚拟环境；仓库内已有的 `.venv` 只是遗留骨架，不应直接用于运行本项目。

```powershell
# 在项目根目录（包含 README.md 的目录）
py -3.13 -m venv .venv-course
.\.venv-course\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 可选：先装 CPU 版 PyTorch，避免拉取不需要的 CUDA 依赖
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

macOS / Linux 可将创建环境的命令换成 `python3.13 -m venv .venv-course` 与 `source .venv-course/bin/activate`。未在 macOS / Linux 上实测；所有实验命令以 CPU 为目标。完整环境版本见 [requirements.txt](requirements.txt)。

## 在 JupyterLab 中查看与运行

```powershell
# 激活上面的环境后，在项目根目录执行
python -m jupyter lab notebooks/IMDB课程设计_完整复现.ipynb
```

直接打开文件即可看到已保存的输出。要重新执行全部代码单元，在 JupyterLab 选择 **Run All Cells**；执行后如保存，请确认每个代码单元都成功完成且指标与上方结果表一致。Notebook 依赖下方冻结的检查点与预测，不会自动重新训练模型。若只需无界面的复核：`python -m src.course_notebook --execute`。

## 复现路线

以下命令都在项目根目录、已激活项目环境的 PowerShell 中运行。

```powershell
# 1) 静态检查与关键口径测试
python -m pytest -q

# 2) 用已有冻结产物重新聚合指标、画图、核对 Notebook
python -m src.course_results
python -m src.course_notebook --execute

# 3) 重建报告与 PPT（会读取当前结果与图表）
python -m src.course_report

# 4) 重建答辩详解 Word（使用已冻结的指标、图表与源码片段）
python -m src.course_defense_guide
```

从头重训的主入口（按需执行，CPU 上 TextCNN / BiLSTM 需较长时间）：

```powershell
python -m src.course_selfsup 3 5
python -m src.course_study lr
python -m src.course_study cnn  --spec random
python -m src.course_study lstm --spec random
python -m src.course_study cnn  --spec w2v100
python -m src.course_study lstm --spec w2v100
python -m src.course_study cnn  --spec sgns_d5_k100_k5
python -m src.course_study lstm --spec sgns_d5_k100_k5
```

`python -m src.course_selfsup` 会产出文件名前缀 `sgns_d5_k100_k5` 的训练集 SGNS 向量；`course_study` 的 `--spec` 即选择该输入目录。训练只修改/生成对应结果目录，是否覆盖原结果取决于各入口实现；如只需复核交付指标，不要随意重训。

## 产物与导航

```text
.
├── README.md                          # 本文件：入口、口径、运行方法
├── requirements.txt                   # 已验证的 Python 依赖
├── configs/                           # 固定协议与配置
├── data/processed/imdb_split.parquet  # 固定划分的评论文本、标签与清洗文本
├── src/                               # 训练、评估、Notebook、图表、报告生成代码
├── notebooks/                         # JupyterLab 中查看的已执行 Notebook
├── artifacts/v3/                      # 最终模型产物、词向量、评估结果
│   ├── results.json                   # 总表；local100 的 clean_enough=false
│   ├── tfidf/                         # 选型记录、最终向量器/模型、评估
│   ├── cnn/  lstm/                    # 按 random / w2v100 / sgns_* 分组的模型、日志、预测
│   └── sgns_d5_k100_k5.json/.npz      # 仅用训练原文训练的 SGNS 输入
├── results/                           # 图、日志、表、模型与快照
├── reports/                           # Word 报告、答辩详解与答辩 PPT
└── tests/                             # 数据、评估、展示口径等自动检查
```

`results/figures/final/` 存放 6 张最终图；`results/tables/` 存放指标表；`results/logs/` 与 `artifacts/v3/**/training.json` 保存训练轨迹。更细的文件说明见 [STRUCTURE.md](STRUCTURE.md)。

## 结果与边界

- TF-IDF + LR 是强基线：规则清晰的词频特征在长评论上优于两层轻量网络。报告保留这一基线，不用随机网络的表现来替代它。
- 本地历史 Word2Vec 的分数只作诊断；严格隔离的 SGNS 对照未取得一致增益，随机初始化在两组网络上仍更强。不把负结果删去，也不据测试集反向调参。
- 模型只进行英文电影评论的二分类，不推断作者身份、政治立场或其他敏感属性；数字与结论仅适用于本课程数据与协议。
- 当前交付是可复查的冻结实验。除非你明确要重跑，本次只校正报告/PPT 文字口径、补充说明与代码附录，没有重新训练或重新选型，也没有改动任何模型指标。

## AI 使用声明与参考文献

AI 辅助的用途和边界见 [AI_USE.md](AI_USE.md)。报告正文中的方括号编号与下方条目对应；引用只用于标注数据、模型方法与软件来源，不改变任何实验结果。

[1] Maas A L, Daly R E, Pham P T, et al. Learning Word Vectors for Sentiment Analysis[C]//Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies. Association for Computational Linguistics, 2011: 142–150. [ACL Anthology](https://aclanthology.org/P11-1015/).

[2] Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine Learning in Python[J]. Journal of Machine Learning Research, 2011, 12(85): 2825–2830. [JMLR](https://jmlr.org/papers/v12/pedregosa11a.html).

[3] Kim Y. Convolutional Neural Networks for Sentence Classification[C]//Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP). Association for Computational Linguistics, 2014: 1746–1751. [DOI: 10.3115/v1/D14-1181](https://doi.org/10.3115/v1/D14-1181).

[4] Hochreiter S, Schmidhuber J. Long Short-Term Memory[J]. Neural Computation, 1997, 9(8): 1735–1780. [DOI: 10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735).

[5] Bahdanau D, Cho K, Bengio Y. Neural Machine Translation by Jointly Learning to Align and Translate[C]//Proceedings of the 4th International Conference on Learning Representations (ICLR). 2016. [arXiv:1409.0473](https://arxiv.org/abs/1409.0473).

[6] Loshchilov I, Hutter F. Decoupled Weight Decay Regularization[C]//Proceedings of the 7th International Conference on Learning Representations (ICLR). 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101).

[7] Mikolov T, Chen K, Corrado G, Dean J. Efficient Estimation of Word Representations in Vector Space[EB/OL]. arXiv:1301.3781, 2013. [arXiv](https://arxiv.org/abs/1301.3781).

[8] Mikolov T, Sutskever I, Chen K, et al. Distributed Representations of Words and Phrases and their Compositionality[C]//Advances in Neural Information Processing Systems 26 (NeurIPS 2013). 2013: 3111–3119. [arXiv:1310.4546](https://arxiv.org/abs/1310.4546).

[9] Paszke A, Gross S, Massa F, et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library[C]//Advances in Neural Information Processing Systems 32 (NeurIPS 2019). 2019: 8024–8035. [arXiv:1912.01703](https://arxiv.org/abs/1912.01703).
