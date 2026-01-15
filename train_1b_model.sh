#!/bin/bash

# ==============================================================================
# Megatron-LM 1B Model Training Script
# ==============================================================================
# 这个脚本用于训练一个约1.35B参数的GPT模型
# 基于原始脚本修改，适配当前Megatron-LM仓库
# ==============================================================================

# 环境变量设置
export OMP_NUM_THREADS=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCHINDUCTOR_COMPILE_THREADS=1

# NCCL配置 (根据您的网络环境调整)
export NCCL_DEBUG=INFO
export NCCL_CROSS_NIC=0
# export NCCL_SOCKET_IFNAME="hsn0,hsn1,hsn2,hsn3"  # 根据实际网络接口调整

# GPU配置
GPUS_PER_NODE=4
export CUDA_VISIBLE_DEVICES="0,1,2,3"

# 分布式训练配置
NNODES=${NNODES:-1}                    # 节点数，默认1
NODE_RANK=${NODE_RANK:-0}               # 当前节点rank，默认0
MASTER_ADDR=${MASTER_ADDR:-localhost}   # Master地址，默认localhost
MASTER_PORT=${MASTER_PORT:-6000}        # Master端口，默认6000

WORLD_SIZE=$((NNODES * GPUS_PER_NODE))

# ==============================================================================
# 路径配置 - 请根据您的实际环境修改这些路径
# ==============================================================================

# Megatron-LM项目路径
MEGATRON_LM_HOME="/home/user/Megatron-LM"

# 检查点保存路径
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${MEGATRON_LM_HOME}/checkpoints/1b_model}"

# 日志保存路径
LOG_PATH="${LOG_PATH:-${MEGATRON_LM_HOME}/logs/1b_model}"

# Tokenizer模型文件路径 (需要提供您自己的tokenizer)
# 支持的类型: Llama2Tokenizer, GPT2BPETokenizer, HuggingFaceTokenizer等
SP_MODEL_FILE="${SP_MODEL_FILE:-/path/to/your/tokenizer.model}"

# 数据路径配置
# 格式: "权重1 路径1前缀 权重2 路径2前缀 ..."
# 注意: 路径是预处理后的二进制文件的前缀 (不包括_text_document.bin/.idx)
DATA_PATH="${DATA_PATH:-0.5 /path/to/dataset1_text_document 0.5 /path/to/dataset2_text_document}"

# 数据缓存路径
DATA_CACHE_PATH="${DATA_CACHE_PATH:-${MEGATRON_LM_HOME}/.cache}"

# 创建必要的目录
mkdir -p "${CHECKPOINT_PATH}"
mkdir -p "${LOG_PATH}"
mkdir -p "${DATA_CACHE_PATH}"

# ==============================================================================
# 分布式训练参数
# ==============================================================================

DISTRIBUTED_ARGS="
    --nproc_per_node ${GPUS_PER_NODE} \
    --nnodes ${NNODES} \
    --node_rank ${NODE_RANK} \
    --master_addr ${MASTER_ADDR} \
    --master_port ${MASTER_PORT}
"

# ==============================================================================
# 模型架构参数 - 1B模型配置
# ==============================================================================

# 批次大小配置
MICRO_BATCH_SIZE=8          # 每个GPU的micro batch size
GLOBAL_BATCH_SIZE=2048      # 全局batch size

GPT_ARGS="
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 1 \
    --num-layers 24 \
    --hidden-size 2048 \
    --num-attention-heads 16 \
    --seq-length 2048 \
    --max-position-embeddings 2048 \
    --micro-batch-size ${MICRO_BATCH_SIZE} \
    --global-batch-size ${GLOBAL_BATCH_SIZE} \
    --ffn-hidden-size 5504 \
    --position-embedding-type rope \
    --swiglu \
    --normalization RMSNorm \
    --disable-bias-linear \
    --untie-embeddings-and-output-weights \
    --attention-dropout 0 \
    --hidden-dropout 0 \
    --use-flash-attn \
    --bf16 \
    --transformer-impl transformer_engine \
    --attention-softmax-in-fp32 \
"

# ==============================================================================
# 训练超参数
# ==============================================================================

TRAINING_ARGS="
    --train-iters 1000000 \
    --lr-decay-iters 1000000 \
    --lr 0.0006 \
    --min-lr 0.0006 \
    --lr-decay-style constant \
    --lr-warmup-iters 2000 \
    --clip-grad 1.0 \
    --weight-decay 0.1 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
"

# ==============================================================================
# 优化器和性能配置
# ==============================================================================

OPTIMIZER_ARGS="
    --use-distributed-optimizer \
    --overlap-grad-reduce \
"
# 其他可选优化:
# --overlap-param-gather      # 需要更多内存，但可能提升性能

# ==============================================================================
# 数据配置
# ==============================================================================

DATA_ARGS="
    --dataloader-type cyclic \
    --tokenizer-type Llama2Tokenizer \
    --tokenizer-model ${SP_MODEL_FILE} \
    --data-path ${DATA_PATH} \
    --data-cache-path ${DATA_CACHE_PATH} \
    --num-workers 4 \
    --split 98,2,0
"
# 注意: 如果使用其他tokenizer类型，请修改 --tokenizer-type
# 可用选项: GPT2BPETokenizer, HuggingFaceTokenizer, SentencePieceTokenizer等

# ==============================================================================
# 日志和检查点配置
# ==============================================================================

OUTPUT_ARGS="
    --log-interval 1 \
    --save-interval 500 \
    --eval-interval 500 \
    --eval-iters 10 \
    --log-params-norm \
    --log-num-zeros-in-grad \
    --log-validation-ppl-to-tensorboard \
    --log-memory-to-tensorboard \
    --log-world-size-to-tensorboard \
    --log-batch-size-to-tensorboard \
    --tensorboard-queue-size 100 \
    --tensorboard-dir ${LOG_PATH} \
    --save ${CHECKPOINT_PATH} \
    --load ${CHECKPOINT_PATH}
"

# ==============================================================================
# 其他配置
# ==============================================================================

MISC_ARGS="
    --distributed-backend nccl \
    --distributed-timeout-minutes 10 \
    --exit-duration-in-mins 28600
"
# --use-checkpoint-opt_param-scheduler  # 如果需要恢复optimizer scheduler状态
# --use-checkpoint-args                 # 如果需要从checkpoint恢复训练参数

# ==============================================================================
# 启动训练
# ==============================================================================

echo "=========================================="
echo "Starting Megatron-LM 1B Model Training"
echo "=========================================="
echo "Megatron-LM Home: ${MEGATRON_LM_HOME}"
echo "Checkpoint Path: ${CHECKPOINT_PATH}"
echo "Log Path: ${LOG_PATH}"
echo "Tokenizer: ${SP_MODEL_FILE}"
echo "Nodes: ${NNODES}"
echo "GPUs per node: ${GPUS_PER_NODE}"
echo "World size: ${WORLD_SIZE}"
echo "Micro batch size: ${MICRO_BATCH_SIZE}"
echo "Global batch size: ${GLOBAL_BATCH_SIZE}"
echo "=========================================="

# 检查tokenizer文件是否存在
if [ ! -f "${SP_MODEL_FILE}" ]; then
    echo "ERROR: Tokenizer file not found: ${SP_MODEL_FILE}"
    echo "Please set SP_MODEL_FILE environment variable to your tokenizer path"
    exit 1
fi

# 启动训练
torchrun ${DISTRIBUTED_ARGS} \
    ${MEGATRON_LM_HOME}/pretrain_gpt.py \
    ${GPT_ARGS} \
    ${TRAINING_ARGS} \
    ${OPTIMIZER_ARGS} \
    ${DATA_ARGS} \
    ${OUTPUT_ARGS} \
    ${MISC_ARGS}

echo "Training completed or interrupted"
