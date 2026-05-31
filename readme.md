# 代码说明

## 环境配置

- Python: 3.12
- PyTorch: 2.6.0
- CUDA: 12.8 (Linux)
- TA-Lib: 0.4.0 (C library) + 0.6.8 (Python)
- 其他依赖: pandas, scikit-learn, numpy, tqdm, joblib, tensorboard, tensorboardX
- 包管理: uv (pip 替代)

详见 `pyproject.toml` 和 `uv.lock`。

## 数据

使用大赛基准代码提供的数据，通过 Baostock 平台下载：

- 数据来源: http://baostock.com/
- 数据获取代码: `get_stock_data.py` (不在 Docker 镜像中)
- 训练数据: `data/train.csv` — 沪深300成分股历史日线数据
- 测试数据: `data/test.csv`
- 特征工程依赖的数据列: 股票代码、日期、开盘、收盘、最高、最低、成交量、成交额、换手率、涨跌幅、振幅、涨跌额

## 预训练模型

未使用预训练模型。模型采用随机初始化，通过 Xavier Uniform 初始化权重，从头训练。

## 算法

### 整体思路介绍

本项目采用 **排序学习 (Learning to Rank)** 方法进行选股：

1. 将选股问题建模为排序问题：每天对候选股票打分，选择 Top-5 等权重持有
2. 使用 `StockTransformer` 架构：同时捕捉单股票历史时序模式 + 日内股票间交互关系
3. 特征工程：股票日线数据 → 158个Alpha类特征 + 39个技术指标特征 = 197维特征
4. 标签构建：基于未来5日开盘价收益率
5. 按最后2个月数据作为验证集，其余为训练集

### 方法的创新点（如果有）

- 在 Transformer 时序编码的基础上引入 **Cross-Stock Attention** 模块，建模同一交易日股票间的相对排序关系
- 使用 **加权排序损失 (WeightedRankingLoss)**：结合 Listwise (KL散度 + Cross Entropy) 和 Pairwise 损失，对其实 Top-K 样本给予更高权重
- 提出 `final_score` 评估指标：(pred_return - random_return) / (max_return - random_return)，消除市场整体涨跌的影响

### 网络结构

```
StockTransformer (增强版):
├── Stock Embedding: Embedding(num_stocks, 32) → Linear(32, d_model)
│     └─ 学习每只股票的固有偏差 (个股阿尔法)
├── Input Projection: Linear(feature_dim, d_model=256)
├── Positional Encoding: Sinusoidal
├── [并行] Temporal Encoders:
│   ├── TransformerEncoder(d_model=256, nhead=8, layers=4, ff=512)
│   └── BiGRU(input=256, hidden=128, 2-layer, bidirectional)
├── Feature Fusion: Concat(Transformer, GRU) → Linear(512, 256) + GELU
├── Feature Attention: 时间维度的注意力聚合
│     └─ + Stock Embedding (加性注入)
├── Cross-Stock Attention (增强版): MultiheadAttention + Gate + FFN
│     └─ 门控机制控制股票间信息流比例
├── Ranking Layers: 3层 MLP (256 → 256 → 128 → 64, LayerNorm + GELU)
└── Score Head: 2层 MLP (64 → 32 → 1, 单值排序分数)
```

- 输入形状: `[batch, num_stocks, 60, 207]` (197 基础 + 10 增强)
- 辅助输入: `stock_indices: [batch, num_stocks]` (股票ID，用于 Embedding 查表)
- 输出形状: `[batch, num_stocks]` (每只股票的排序分数)

### 损失函数

`CombinedRankingLoss` 组合损失 (两阶段优化)：

1. **LambdaRank Loss (ApproxNDCG)**: 直接优化 Top-K NDCG 排序指标
2. **WeightedRankingLoss**: 加权 Listwise + Pairwise 组合
3. 混合权重: `lambda_weight=0.4`, `ranking_weight=0.6`

### 数据扩增

未使用数据扩增。

### 模型集成

未使用模型集成。

### 算法的其他细节

- 优化器: AdamW, learning_rate=1e-4, weight_decay=1e-5
- 学习率调度: Linear Warmup (5 epochs) → Cosine Annealing
- 标签构建: 70% 5日收益 + 30% 3日收益 (提升标签稳定性)
- 增强特征: 日内位置、跳空缺口、量比、价格加速度、量价背离等10个
- 梯度累加: batch_size=4, accumulation_steps=4 (等效 batch_size=16)
- 梯度裁剪: max_grad_norm=5.0
- AMP 混合精度训练 (GPU)
- Dropout: 0.2
- 随机种子: 42 (保证可复现)

## 训练流程

`train.sh` 调用 `code/src/train.py`：

1. **数据加载**: 读取 `data/train.csv`，设置随机种子，自动选择设备 (CUDA/MPS/CPU)
2. **数据划分**: `split_train_val_by_last_month()` 按最后2个月切分验证集
3. **特征工程**: 并行计算 158+39=197 维特征 (TA-Lib加速，多进程处理)
4. **标准化**: StandardScaler 拟合训练集，变换训练集和验证集
5. **数据集构建**: `create_ranking_dataset_vectorized()` 向量化构建按日排序样本
6. **模型初始化**: StockTransformer，Xavier Uniform 初始化
7. **训练循环** (50 epochs):
   - 前向传播 → 计算加权排序损失 → 梯度累加反向传播
   - 验证集评估 (计算 `final_score`)
   - 学习率调度
   - 保存 `final_score` 最高的模型权重
8. **输出**: `model/{sequence_length}_{feature_num}_optimized/best_model.pth`, `scaler.pkl`, `config.json`

## 推理流程

`test.sh` 调用 `code/src/test.py`：

1. **数据加载**: 读取 `data/train.csv`，获取最新交易日
2. **特征工程**: 与训练一致的特征计算 (多进程)
3. **标准化**: 加载 `scaler.pkl` 进行特征标准化
4. **序列构建**: 对每只股票提取最近60个交易日的特征序列
5. **模型推理**: 加载 `best_model.pth`，GPU 推理得到排序分数
6. **输出**: Top-5 股票代码 + 等权 0.2，写入 `output/result.csv`

## 其他注意事项

1. **验证集划分**: 按时间划分，最后2个月作为验证集，验证集保留序列上下文避免数据泄露
2. **特征工程**: 使用 TA-Lib C 库加速，需要在 Docker 中预编译安装
3. **多进程**: 入口使用 `mp.set_start_method('spawn')`，确保 Linux/macOS/Windows 兼容
4. **离线运行**: 训练和推理不依赖任何网络请求，所有数据在本地
5. **可复现性**: 固定 seed=42，cuDNN deterministic=True，DataLoader num_workers=0
6. **硬件适配**: 配置针对 8GB VRAM (RTX 4060) 和 16GB RAM 优化
