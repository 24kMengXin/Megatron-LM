#!/bin/bash

# ==============================================================================
# Megatron-LM 1B模型快速开始脚本
# ==============================================================================
# 这个脚本用于快速测试训练流程 (使用mock数据)
# ==============================================================================

set -e

# 颜色输出
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${GREEN}=========================================="
echo "Megatron-LM 1B模型快速开始"
echo -e "==========================================${NC}"

# ==============================================================================
# 步骤1: 检查环境
# ==============================================================================

echo -e "\n${YELLOW}步骤1: 检查环境${NC}"

# 检查Python
if ! command -v python &> /dev/null; then
    echo -e "${RED}错误: 未找到Python${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Python: $(python --version)${NC}"

# 检查PyTorch
if ! python -c "import torch" 2>/dev/null; then
    echo -e "${RED}错误: 未安装PyTorch${NC}"
    exit 1
fi
echo -e "${GREEN}✓ PyTorch: $(python -c 'import torch; print(torch.__version__)')${NC}"

# 检查GPU
if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo -e "${RED}错误: 未检测到GPU${NC}"
    exit 1
fi
GPU_COUNT=$(python -c "import torch; print(torch.cuda.device_count())")
echo -e "${GREEN}✓ GPU数量: ${GPU_COUNT}${NC}"

# ==============================================================================
# 步骤2: 提供tokenizer路径
# ==============================================================================

echo -e "\n${YELLOW}步骤2: 配置Tokenizer${NC}"

if [ -z "${TOKENIZER_MODEL}" ]; then
    echo -e "${YELLOW}请提供tokenizer文件路径:${NC}"
    echo ""
    echo "选项1: 使用环境变量"
    echo -e "${GREEN}  export TOKENIZER_MODEL=/path/to/tokenizer.model${NC}"
    echo ""
    echo "选项2: 使用LLaMA2的tokenizer"
    echo -e "${GREEN}  wget https://huggingface.co/meta-llama/Llama-2-7b/resolve/main/tokenizer.model${NC}"
    echo ""
    echo "选项3: 使用GPT2 tokenizer (不需要额外文件)"
    echo -e "${GREEN}  export USE_GPT2_TOKENIZER=1${NC}"
    echo ""
    read -p "是否使用GPT2 tokenizer进行测试? [y/N] " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        export USE_GPT2_TOKENIZER=1
        echo -e "${GREEN}✓ 将使用GPT2 tokenizer${NC}"
    else
        echo -e "${RED}错误: 需要提供tokenizer${NC}"
        exit 1
    fi
else
    if [ ! -f "${TOKENIZER_MODEL}" ]; then
        echo -e "${RED}错误: Tokenizer文件不存在: ${TOKENIZER_MODEL}${NC}"
        exit 1
    fi
    echo -e "${GREEN}✓ Tokenizer: ${TOKENIZER_MODEL}${NC}"
fi

# ==============================================================================
# 步骤3: 创建示例数据 (用于测试)
# ==============================================================================

echo -e "\n${YELLOW}步骤3: 创建示例数据${NC}"

MEGATRON_HOME="/home/user/Megatron-LM"
DATA_DIR="${MEGATRON_HOME}/data/test_1b"
mkdir -p "${DATA_DIR}"

# 创建一个小的JSONL文件用于测试
SAMPLE_JSONL="${DATA_DIR}/sample.jsonl"

if [ ! -f "${SAMPLE_JSONL}" ]; then
    echo -e "${YELLOW}创建示例JSONL文件...${NC}"
    cat > "${SAMPLE_JSONL}" << 'EOF'
{"text": "The quick brown fox jumps over the lazy dog. This is a sample sentence for testing."}
{"text": "Machine learning is a subset of artificial intelligence that focuses on data and algorithms."}
{"text": "Python is a popular programming language for data science and machine learning applications."}
{"text": "Deep learning models require large amounts of data and computational resources for training."}
{"text": "Natural language processing enables computers to understand and generate human language."}
{"text": "Transformers have revolutionized the field of natural language processing in recent years."}
{"text": "GPT models are based on the transformer architecture and trained on massive text datasets."}
{"text": "Training large language models requires distributed computing across multiple GPUs."}
{"text": "Megatron-LM is a framework for training large transformer models at scale."}
{"text": "Model parallelism allows training models that don't fit on a single GPU."}
EOF
    echo -e "${GREEN}✓ 创建了示例数据: ${SAMPLE_JSONL}${NC}"
else
    echo -e "${GREEN}✓ 使用现有数据: ${SAMPLE_JSONL}${NC}"
fi

# 重复数据以获得足够的样本进行测试
REPEATED_JSONL="${DATA_DIR}/sample_repeated.jsonl"
if [ ! -f "${REPEATED_JSONL}" ]; then
    echo -e "${YELLOW}生成更多测试数据...${NC}"
    for i in {1..100}; do
        cat "${SAMPLE_JSONL}" >> "${REPEATED_JSONL}"
    done
    echo -e "${GREEN}✓ 生成了1000行测试数据${NC}"
fi

# ==============================================================================
# 步骤4: 预处理数据
# ==============================================================================

echo -e "\n${YELLOW}步骤4: 预处理数据${NC}"

PROCESSED_DATA="${DATA_DIR}/processed"

if [ ! -f "${PROCESSED_DATA}_text_document.bin" ]; then
    if [ -n "${USE_GPT2_TOKENIZER}" ]; then
        echo -e "${YELLOW}使用GPT2 tokenizer预处理...${NC}"
        python ${MEGATRON_HOME}/tools/preprocess_data.py \
            --input "${REPEATED_JSONL}" \
            --output-prefix "${PROCESSED_DATA}" \
            --tokenizer-type GPT2BPETokenizer \
            --vocab-file gpt2-vocab.json \
            --merge-file gpt2-merges.txt \
            --workers 4 \
            --append-eod
    else
        echo -e "${YELLOW}使用Llama2 tokenizer预处理...${NC}"
        python ${MEGATRON_HOME}/tools/preprocess_data.py \
            --input "${REPEATED_JSONL}" \
            --output-prefix "${PROCESSED_DATA}" \
            --tokenizer-type Llama2Tokenizer \
            --tokenizer-model "${TOKENIZER_MODEL}" \
            --workers 4 \
            --append-eod
    fi
    echo -e "${GREEN}✓ 数据预处理完成${NC}"
else
    echo -e "${GREEN}✓ 使用已有的预处理数据${NC}"
fi

# ==============================================================================
# 步骤5: 准备训练配置
# ==============================================================================

echo -e "\n${YELLOW}步骤5: 准备训练配置${NC}"

# 根据GPU数量调整配置
if [ ${GPU_COUNT} -ge 4 ]; then
    GPUS_TO_USE=4
elif [ ${GPU_COUNT} -ge 2 ]; then
    GPUS_TO_USE=2
else
    GPUS_TO_USE=1
fi

echo -e "${GREEN}✓ 将使用 ${GPUS_TO_USE} 个GPU进行训练${NC}"

# 创建快速测试训练脚本
QUICK_TRAIN_SCRIPT="${MEGATRON_HOME}/quick_train_test.sh"

cat > "${QUICK_TRAIN_SCRIPT}" << EOF
#!/bin/bash

# 快速测试配置 - 仅训练几个iteration
export CUDA_VISIBLE_DEVICES="0$(seq -s, 1 $((GPUS_TO_USE-1)))"

MEGATRON_HOME="${MEGATRON_HOME}"
CHECKPOINT_PATH="\${MEGATRON_HOME}/checkpoints/test_1b"
LOG_PATH="\${MEGATRON_HOME}/logs/test_1b"

mkdir -p "\${CHECKPOINT_PATH}"
mkdir -p "\${LOG_PATH}"

# 小批次配置用于快速测试
MICRO_BATCH=2
GLOBAL_BATCH=$((MICRO_BATCH * GPUS_TO_USE * 2))

DISTRIBUTED_ARGS="
    --nproc_per_node ${GPUS_TO_USE} \
    --nnodes 1 \
    --node_rank 0 \
    --master_addr localhost \
    --master_port 6000
"

GPT_ARGS="
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 1 \
    --num-layers 24 \
    --hidden-size 2048 \
    --num-attention-heads 16 \
    --seq-length 512 \
    --max-position-embeddings 512 \
    --micro-batch-size \${MICRO_BATCH} \
    --global-batch-size \${GLOBAL_BATCH} \
    --ffn-hidden-size 5504 \
    --position-embedding-type rope \
    --swiglu \
    --normalization RMSNorm \
    --disable-bias-linear \
    --untie-embeddings-and-output-weights \
    --attention-dropout 0 \
    --hidden-dropout 0 \
    --bf16 \
    --use-flash-attn \
"

TRAINING_ARGS="
    --train-iters 10 \
    --lr 0.0001 \
    --min-lr 0.00001 \
    --lr-decay-style cosine \
    --lr-warmup-iters 5 \
    --clip-grad 1.0 \
    --weight-decay 0.1 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
"

if [ -n "${USE_GPT2_TOKENIZER}" ]; then
    DATA_ARGS="
        --dataloader-type cyclic \
        --tokenizer-type GPT2BPETokenizer \
        --vocab-file gpt2-vocab.json \
        --merge-file gpt2-merges.txt \
        --data-path ${PROCESSED_DATA}_text_document \
        --split 98,2,0 \
        --num-workers 2
    "
else
    DATA_ARGS="
        --dataloader-type cyclic \
        --tokenizer-type Llama2Tokenizer \
        --tokenizer-model ${TOKENIZER_MODEL} \
        --data-path ${PROCESSED_DATA}_text_document \
        --split 98,2,0 \
        --num-workers 2
    "
fi

OUTPUT_ARGS="
    --log-interval 1 \
    --save-interval 10000 \
    --eval-interval 5 \
    --eval-iters 2 \
    --tensorboard-dir \${LOG_PATH} \
    --save \${CHECKPOINT_PATH} \
    --load \${CHECKPOINT_PATH}
"

echo "开始快速测试训练 (10 iterations)..."
echo "如果一切正常，您可以用 train_1b_model.sh 进行完整训练"

torchrun \${DISTRIBUTED_ARGS} \
    \${MEGATRON_HOME}/pretrain_gpt.py \
    \${GPT_ARGS} \
    \${TRAINING_ARGS} \
    \${DATA_ARGS} \
    \${OUTPUT_ARGS} \
    --distributed-backend nccl \
    --distributed-timeout-minutes 10
EOF

chmod +x "${QUICK_TRAIN_SCRIPT}"

echo -e "${GREEN}✓ 训练脚本已准备: ${QUICK_TRAIN_SCRIPT}${NC}"

# ==============================================================================
# 步骤6: 运行快速测试
# ==============================================================================

echo -e "\n${YELLOW}=========================================="
echo "准备就绪!"
echo -e "==========================================${NC}"

echo -e "\n现在可以运行快速测试 (10个iterations):"
echo -e "${GREEN}${QUICK_TRAIN_SCRIPT}${NC}"

echo -e "\n或者直接运行:"
read -p "是否现在开始快速测试训练? [y/N] " -n 1 -r
echo

if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo -e "\n${GREEN}开始快速测试训练...${NC}\n"
    bash "${QUICK_TRAIN_SCRIPT}"

    echo -e "\n${GREEN}=========================================="
    echo "快速测试完成!"
    echo -e "==========================================${NC}"

    echo -e "\n${YELLOW}下一步:${NC}"
    echo "1. 准备您的真实训练数据"
    echo "2. 配置tokenizer和数据路径"
    echo "3. 运行完整训练: ./train_1b_model.sh"
else
    echo -e "\n稍后可以手动运行: ${GREEN}${QUICK_TRAIN_SCRIPT}${NC}"
fi
