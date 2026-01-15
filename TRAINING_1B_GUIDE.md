# Megatron-LM 1B模型训练指南

本指南帮助您使用Megatron-LM框架训练一个约1.35B参数的GPT模型。

## 📋 目录

1. [模型配置说明](#模型配置说明)
2. [环境准备](#环境准备)
3. [数据准备](#数据准备)
4. [训练启动](#训练启动)
5. [常见问题](#常见问题)

---

## 模型配置说明

### 参数量计算

您的脚本配置的模型参数如下：

| 配置项 | 值 | 说明 |
|--------|-----|------|
| `num-layers` | 24 | Transformer层数 |
| `hidden-size` | 2048 | 隐藏层维度 |
| `num-attention-heads` | 16 | 注意力头数 |
| `ffn-hidden-size` | 5504 | FFN中间层维度 |
| `seq-length` | 2048 | 序列长度 |

**估算参数量**: 约 **1.35B** (十亿) 参数

- 24层 × 每层50.6M参数 = 1.21B
- Embedding层 ≈ 65.5M (假设vocab_size=32000)
- Output层 ≈ 65.5M (untied embeddings)

**结论**: ✅ 这个配置完全适合训练1B规模的模型！

---

## 环境准备

### 1. 依赖安装

```bash
# 进入Megatron-LM目录
cd /home/user/Megatron-LM

# 安装依赖 (如果还没安装)
pip install --no-build-isolation .[mlm,dev]

# 安装sentencepiece (如果使用Llama2Tokenizer)
pip install sentencepiece
```

### 2. 检查环境

```bash
# 检查GPU
nvidia-smi

# 检查NCCL
python -c "import torch; print(torch.cuda.nccl.version())"

# 检查PyTorch
python -c "import torch; print(torch.__version__)"
```

---

## 数据准备

### 方法1: 从JSONL文件准备数据

#### 步骤1: 准备JSONL格式数据

创建一个JSONL文件，每行是一个JSON对象:

```jsonl
{"text": "This is the first training sample..."}
{"text": "This is the second training sample..."}
{"text": "This is the third training sample..."}
```

#### 步骤2: 预处理数据

```bash
# 使用Llama2Tokenizer预处理
python tools/preprocess_data.py \
    --input /path/to/your/data.jsonl \
    --output-prefix /path/to/output/processed_data \
    --tokenizer-type Llama2Tokenizer \
    --tokenizer-model /path/to/your/tokenizer.model \
    --workers 8 \
    --append-eod

# 这将生成两个文件:
# - processed_data_text_document.bin
# - processed_data_text_document.idx
```

**重要**: 在训练脚本的 `DATA_PATH` 中，使用 `/path/to/output/processed_data` (不包括 `_text_document.bin` 后缀)

### 方法2: 使用多个数据集

如果您有多个数据集，可以指定权重:

```bash
# 在训练脚本中设置 DATA_PATH
export DATA_PATH="0.5 /path/to/dataset1_text_document 0.3 /path/to/dataset2_text_document 0.2 /path/to/dataset3_text_document"
```

权重会自动归一化，总和不需要等于1。

### Tokenizer类型

根据您的tokenizer类型，修改训练脚本中的 `--tokenizer-type`:

- `Llama2Tokenizer`: LLaMA/LLaMA2的SentencePiece tokenizer
- `GPT2BPETokenizer`: GPT-2/GPT-3的BPE tokenizer
- `HuggingFaceTokenizer`: HuggingFace的tokenizer
- `SentencePieceTokenizer`: 通用SentencePiece tokenizer

---

## 训练启动

### 单节点训练 (推荐用于开始)

```bash
# 给脚本添加执行权限
chmod +x train_1b_model.sh

# 设置必要的环境变量
export SP_MODEL_FILE="/path/to/your/tokenizer.model"
export DATA_PATH="1.0 /path/to/your/processed_data_text_document"

# 单节点4卡训练
export NNODES=1
export NODE_RANK=0
export MASTER_ADDR=localhost
export MASTER_PORT=6000

# 启动训练
./train_1b_model.sh
```

### 多节点训练

```bash
# 节点1 (master节点)
export NNODES=2
export NODE_RANK=0
export MASTER_ADDR=192.168.1.100  # 第一个节点的IP
export MASTER_PORT=6000
./train_1b_model.sh

# 节点2
export NNODES=2
export NODE_RANK=1
export MASTER_ADDR=192.168.1.100  # 第一个节点的IP
export MASTER_PORT=6000
./train_1b_model.sh
```

### 调整批次大小

如果遇到OOM (Out of Memory):

```bash
# 在train_1b_model.sh中修改:
MICRO_BATCH_SIZE=4      # 从8降到4
GLOBAL_BATCH_SIZE=1024  # 从2048降到1024
```

或者启用gradient accumulation:

```bash
# Gradient accumulation steps = GLOBAL_BATCH_SIZE / (MICRO_BATCH_SIZE * WORLD_SIZE)
# 例如: 2048 / (8 * 4) = 64步累积
```

---

## 配置对比

### 原始脚本 vs 新脚本的主要区别

| 项目 | 原始脚本 | 新脚本 | 说明 |
|------|----------|--------|------|
| **pretrain_gpt.py路径** | `/home/u5o/yaolu.u5o/codebase/pretrain_gpt.py` | `${MEGATRON_LM_HOME}/pretrain_gpt.py` | 使用仓库中的标准脚本 |
| **NNODES/NODE_RANK** | 被注释 | 使用环境变量默认值 | 支持单节点和多节点 |
| **MASTER_ADDR/PORT** | 被注释 | 使用环境变量默认值 | 更灵活的配置 |
| **路径配置** | 硬编码 | 使用变量和默认值 | 易于修改 |
| **数据路径格式** | 完整路径 | 使用环境变量 | 更清晰的配置 |

### 保持一致的配置

以下配置与您的原始脚本**完全一致**:

- ✅ 模型架构 (24层, 2048 hidden, 16头, 5504 FFN)
- ✅ 训练超参数 (lr=0.0006, warmup=2000, weight-decay=0.1)
- ✅ 优化器配置 (Adam β1=0.9, β2=0.95)
- ✅ 批次大小 (micro=8, global=2048)
- ✅ 位置编码 (RoPE)
- ✅ 激活函数 (SwiGLU)
- ✅ 归一化 (RMSNorm)
- ✅ 精度 (BF16)

---

## 监控训练

### 使用TensorBoard

```bash
# 在另一个终端启动TensorBoard
tensorboard --logdir=/home/user/Megatron-LM/logs/1b_model --port=6006

# 在浏览器中打开
# http://localhost:6006
```

### 查看日志

训练日志会同时输出到:
1. 终端 (标准输出)
2. TensorBoard (指标可视化)

关键指标:
- `lm loss`: 语言模型损失
- `learning-rate`: 当前学习率
- `grad-norm`: 梯度范数
- `params-norm`: 参数范数
- `consumed_samples`: 已处理的样本数

---

## 常见问题

### Q1: 如何降低显存使用?

**方法1**: 减小批次大小
```bash
MICRO_BATCH_SIZE=4  # 或更小
```

**方法2**: 启用激活重计算 (activation checkpointing)
```bash
# 在GPT_ARGS中添加:
--recompute-activations \
--recompute-granularity full \
--recompute-method uniform
```

**方法3**: 使用序列并行 (如果使用TP>1)
```bash
--sequence-parallel
```

### Q2: 如何加快训练速度?

**方法1**: 启用通信-计算overlap
```bash
--overlap-grad-reduce \
--overlap-param-gather
```

**方法2**: 使用FP8训练 (需要H100或更新的GPU)
```bash
--fp8-hybrid \
--fp8-amax-history-len 1024 \
--fp8-amax-compute-algo max
```

**方法3**: 调整并行策略
```bash
# 例如: 8卡可以使用TP=2
--tensor-model-parallel-size 2
```

### Q3: 训练中断后如何恢复?

训练会自动保存检查点到 `CHECKPOINT_PATH`。重新运行相同的命令即可从最新检查点恢复:

```bash
./train_1b_model.sh  # 自动从最新checkpoint恢复
```

### Q4: 如何验证数据预处理是否正确?

```bash
# 检查生成的文件
ls -lh /path/to/output/processed_data_text_document.*

# 应该看到:
# processed_data_text_document.bin  (数据文件)
# processed_data_text_document.idx  (索引文件)
```

### Q5: 遇到NCCL错误怎么办?

```bash
# 设置更详细的NCCL调试信息
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL

# 如果是网络相关问题，指定网络接口
export NCCL_SOCKET_IFNAME=eth0  # 替换为您的网络接口名
```

### Q6: 如何估算训练时间?

公式:
```
训练时间 = (总token数) / (吞吐量 tokens/sec)
```

吞吐量估算:
- 4x A100 (80GB): 约 50K-70K tokens/sec
- 8x A100 (80GB): 约 100K-140K tokens/sec

示例:
- 训练1T tokens，使用8x A100
- 吞吐量: 120K tokens/sec
- 时间: 1T / 120K ≈ 8.3M秒 ≈ 96天

建议使用更多GPU来缩短训练时间。

---

## 下一步

1. ✅ 准备并预处理您的训练数据
2. ✅ 配置tokenizer路径和数据路径
3. ✅ 运行训练脚本
4. ✅ 使用TensorBoard监控训练
5. ✅ 根据需要调整超参数

祝训练顺利! 🚀

## 参考资源

- [Megatron-LM官方文档](https://docs.nvidia.com/Megatron-Core/)
- [数据预处理工具](./tools/preprocess_data.py)
- [训练示例](./examples/)
- [性能优化指南](https://docs.nvidia.com/nemo-framework/user-guide/latest/performance/performance-guide.html)
