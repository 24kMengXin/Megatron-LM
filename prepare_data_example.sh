#!/bin/bash

# ==============================================================================
# Megatron-LM 数据预处理示例脚本
# ==============================================================================
# 这个脚本演示如何将原始文本数据转换为Megatron-LM训练所需的格式
# ==============================================================================

set -e  # 遇到错误立即退出

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=========================================="
echo "Megatron-LM 数据预处理示例"
echo -e "==========================================${NC}"

# ==============================================================================
# 配置参数
# ==============================================================================

# Megatron-LM路径
MEGATRON_LM_HOME="${MEGATRON_LM_HOME:-/home/user/Megatron-LM}"

# 输入数据路径 (JSONL格式)
INPUT_FILE="${INPUT_FILE:-/path/to/your/data.jsonl}"

# 输出路径前缀
OUTPUT_PREFIX="${OUTPUT_PREFIX:-${MEGATRON_LM_HOME}/data/processed/my_dataset}"

# Tokenizer配置
TOKENIZER_TYPE="${TOKENIZER_TYPE:-Llama2Tokenizer}"
TOKENIZER_MODEL="${TOKENIZER_MODEL:-/path/to/your/tokenizer.model}"

# 处理参数
NUM_WORKERS="${NUM_WORKERS:-8}"

# ==============================================================================
# 检查输入
# ==============================================================================

echo -e "\n${YELLOW}检查输入文件...${NC}"

if [ ! -f "${INPUT_FILE}" ]; then
    echo -e "${RED}错误: 输入文件不存在: ${INPUT_FILE}${NC}"
    echo -e "${YELLOW}提示: 请设置环境变量 INPUT_FILE 指向您的JSONL文件${NC}"
    echo -e "${YELLOW}示例: export INPUT_FILE=/path/to/your/data.jsonl${NC}"
    exit 1
fi

if [ ! -f "${TOKENIZER_MODEL}" ]; then
    echo -e "${RED}错误: Tokenizer文件不存在: ${TOKENIZER_MODEL}${NC}"
    echo -e "${YELLOW}提示: 请设置环境变量 TOKENIZER_MODEL 指向您的tokenizer文件${NC}"
    echo -e "${YELLOW}示例: export TOKENIZER_MODEL=/path/to/tokenizer.model${NC}"
    exit 1
fi

echo -e "${GREEN}✓ 输入文件存在: ${INPUT_FILE}${NC}"
echo -e "${GREEN}✓ Tokenizer存在: ${TOKENIZER_MODEL}${NC}"

# ==============================================================================
# 创建输出目录
# ==============================================================================

OUTPUT_DIR=$(dirname "${OUTPUT_PREFIX}")
mkdir -p "${OUTPUT_DIR}"
echo -e "${GREEN}✓ 输出目录: ${OUTPUT_DIR}${NC}"

# ==============================================================================
# 预处理数据
# ==============================================================================

echo -e "\n${YELLOW}开始预处理数据...${NC}"
echo "配置信息:"
echo "  - 输入文件: ${INPUT_FILE}"
echo "  - 输出前缀: ${OUTPUT_PREFIX}"
echo "  - Tokenizer类型: ${TOKENIZER_TYPE}"
echo "  - 并行worker数: ${NUM_WORKERS}"

python ${MEGATRON_LM_HOME}/tools/preprocess_data.py \
    --input "${INPUT_FILE}" \
    --output-prefix "${OUTPUT_PREFIX}" \
    --tokenizer-type "${TOKENIZER_TYPE}" \
    --tokenizer-model "${TOKENIZER_MODEL}" \
    --workers ${NUM_WORKERS} \
    --append-eod \
    --log-interval 1000

# ==============================================================================
# 检查输出
# ==============================================================================

echo -e "\n${YELLOW}检查输出文件...${NC}"

BIN_FILE="${OUTPUT_PREFIX}_text_document.bin"
IDX_FILE="${OUTPUT_PREFIX}_text_document.idx"

if [ -f "${BIN_FILE}" ] && [ -f "${IDX_FILE}" ]; then
    echo -e "${GREEN}✓ 预处理成功!${NC}"
    echo -e "\n生成的文件:"
    ls -lh "${BIN_FILE}"
    ls -lh "${IDX_FILE}"

    echo -e "\n${GREEN}=========================================="
    echo "预处理完成!"
    echo -e "==========================================${NC}"

    echo -e "\n${YELLOW}下一步:${NC}"
    echo "在训练脚本中设置以下环境变量:"
    echo ""
    echo -e "${GREEN}export DATA_PATH=\"1.0 ${OUTPUT_PREFIX}_text_document\"${NC}"
    echo ""
    echo "然后运行训练脚本:"
    echo -e "${GREEN}./train_1b_model.sh${NC}"

else
    echo -e "${RED}错误: 预处理失败，未生成输出文件${NC}"
    exit 1
fi

# ==============================================================================
# 数据统计 (可选)
# ==============================================================================

echo -e "\n${YELLOW}提示: 您可以使用以下命令检查数据集信息:${NC}"
echo ""
echo "python -c \""
echo "import numpy as np"
echo "idx = np.fromfile('${IDX_FILE}', dtype=np.int32)"
echo "print(f'文档数: {len(idx)//2 - 1}')"
echo "print(f'总token数: {idx[-1]}')"
echo "\""
