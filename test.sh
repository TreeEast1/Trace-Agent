#!/bin/bash
# TRACE-Agent 测试脚本 (使用conda xai环境)

echo "======================================================================"
echo "TRACE-Agent 系统测试"
echo "======================================================================"

# 激活conda环境
echo ""
echo "[1/2] 激活conda环境 xai..."
eval "$(conda shell.bash hook)"
conda activate xai

if [ $? -ne 0 ]; then
    echo "✗ 错误: 无法激活conda环境 xai"
    exit 1
fi

echo "✓ conda环境 xai 已激活"

# 运行测试
echo ""
echo "[2/2] 运行系统测试..."
echo "======================================================================"
echo ""

python test_system.py

echo ""
echo "======================================================================"
echo "如果测试通过,可以运行:"
echo "  bash run.sh              # 单样本分析"
echo "  bash run_batch.sh 20     # 批量分析(20个样本)"
echo "======================================================================"
