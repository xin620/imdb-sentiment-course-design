# 项目目录结构

最终交付以 **v3** 为准。先读 [README.md](README.md) 了解结果口径、环境与运行入口；本文件只负责说明文件放在哪里，以及哪些是历史材料。

```text
课程设计/
├── README.md                          # 最终入口：交付物、结果表、口径、环境与命令
├── requirements.txt                   # 已验证的依赖版本
├── STRUCTURE.md                       # 本文件
├── AI_USE.md                          # AI 使用范围声明（提交前本人签名）
├── .gitignore                         # Git 忽略原始语料、遗留环境与历史大产物
├── configs/protocol.json              # 固定数据协议与随机种子等配置
├── data/processed/
│   ├── imdb_split.parquet             # 固定 train/val/test 原文、标签、清洗文本
│   └── archive_audit.json             # 原始归档来源与校验记录
├── src/
│   ├── course_selfsup.py              # 仅用 22,500 条训练原文训练 100 维 SGNS
│   ├── course_study.py                # TF-IDF+LR、TextCNN、BiLSTM 训练/评估
│   ├── course_results.py              # 聚合冻结 v3 产物、重算指标、绘图与 Notebook 核对
│   ├── course_notebook.py             # 生成并执行完整复现 Notebook
│   ├── course_report.py               # 生成 Word 报告（含核心代码附录）与答辩 PPT
│   ├── course_defense_guide.py        # 生成答辩详解 Word（架构图、源码导读、讲稿与问答）
│   ├── course_examples.py             # 预测/错误样例的复核材料
│   ├── common.py, data.py, vocab.py   # 数据读取、切分、清洗与词表
│   ├── baseline.py, models.py, word2vec.py, network.py  # 历史算法组件与基线
│   └── 其它旧版 / 探索脚本             # 保留供追溯，不作为 v3 主要入口
├── notebooks/
│   ├── IMDB课程设计_完整复现.ipynb     # 当前正式、已执行、可在 JupyterLab 打开
│   └── 选做1_Word2Vec词向量与情感分析.ipynb  # 旧版 32 维实验，仅历史记录
├── artifacts/v3/                      # 最终实验的权威产物
│   ├── results.json                   # 9 行总表：1 个 TF-IDF + 4 组 TextCNN + 4 组 BiLSTM
│   ├── paired_metrics.json            # 配对比较
│   ├── audit.json                     # 预测对齐、形状等检查结果
│   ├── embedding_neighbors.json       # 词向量近邻描述性检查
│   ├── error_examples.json             # 错误/边界样例的固定索引
│   ├── sgns_d5_k100_k5.json/.npz      # 仅训练文本自训练的 SGNS 向量与元数据
│   ├── tfidf/                         # selection.json、evaluation.json、模型与向量器
│   └── cnn/, lstm/                    # 各含 random / w2v100 / sgns_d5_k100_k5
│       └── <输入>/                    # evaluation.json、training.json、test_predictions.npy 等
├── results/
│   ├── figures/final/                 # 报告实际使用的 6 张最终图
│   ├── figures/defense/               # 答辩详解使用的流程图、TextCNN、BiLSTM 与 SGNS 结构图
│   ├── logs/                          # 训练/搜索日志
│   ├── metrics/, tables/, models/     # 历史与中间产物；v3 以 artifacts/v3 为准
│   └── ...
├── reports/
│   ├── IMDB电影评论情感分类_课程设计报告.docx
│   ├── IMDB电影评论情感分类_答辩详解.docx
│   ├── IMDB电影评论情感分类_课程答辩.pptx
│   └── v2/                            # 旧版报告，仅追溯
├── tests/
│   ├── test_core.py                   # 核心协议、指标和结果口径检查
│   └── test_embedding_compare.py      # 输入对照相关检查
└── artifacts/v2, artifacts/review, .venv  # 历史产物或遗留环境；不要作为当前交付入口
```

## v3 的关键文件

- **指标总表**：`artifacts/v3/results.json` 的 `results` 有 9 行；最终报告只引用这里的冻结值。
- **逐模型预测**：各 `<输入>/test_predictions.npy` 与官方测试行序对齐；`evaluation.json` 保存验证/测试与 unseen 指标。
- **TF-IDF 最终模型**：`artifacts/v3/tfidf/selection.json` 记录选型，最终向量器/分类器在 train+val 上重拟合；其验证子集 99.60% 是拟合内指标。
- **隔离标记**：`results.json` 中 `embedding == "local100"` 的两行 `clean_enough` 为 `false`，表示其预训练元数据覆盖 50,000 行全量文本（含测试），只能作为诊断。SGNS 只读取 22,500 条训练原文。
- **报告与幻灯片**：由 `python -m src.course_report` 根据冻结结果和 `results/figures/final/` 生成；报告附录 B 的代码片段来自最终源码摘录，并在正文中给出源文件行号。
- **答辩详解**：由 `python -m src.course_defense_guide` 生成，使用冻结结果、`results/figures/defense/` 结构图与 `results/figures/final/` 实验图，包含 43 页、6 张图、36 张表及 Q01–Q60 追问题库。
- **引用与声明**：报告设有独立的 9 条参考文献页，正文以 `[1]`–`[9]` 标注来源；AI 辅助范围见根目录的 `AI_USE.md`。

## 历史材料与避免混用

- `artifacts/v2/`、`reports/v2/`、旧版 Notebook 与部分 `results/` 根目录下的中间模型/日志属于早期实验，保留用于追溯，不应当作最终指标来源。不同维度的 Word2Vec、32 维与 100 维实验结果不要合并报告。
- `.venv/` 是不含依赖的旧环境骨架，不要在说明里把它当作可运行环境。请按 README 创建并激活新的虚拟环境。
- 重新运行会重训的入口（如 `course_selfsup`、`course_study`）前，请先备份 `artifacts/v3/`；仅生成报告、图表或更新文字不会改动模型权重与冻结指标。
