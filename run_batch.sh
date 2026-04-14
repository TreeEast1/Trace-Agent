#!/bin/bash
# TRACE-Agent 批量分析脚本 (使用conda xai环境)

echo "======================================================================"
echo "TRACE-Agent 批量分析"
echo "======================================================================"

# 激活conda环境
echo ""
echo "[1/3] 激活conda环境 xai..."
eval "$(conda shell.bash hook)"
conda activate xai

if [ $? -ne 0 ]; then
    echo "✗ 错误: 无法激活conda环境 xai"
    exit 1
fi

echo "✓ conda环境 xai 已激活"

# 检查依赖
echo ""
echo "[2/3] 检查依赖..."
python -c "import torch, shap, matplotlib" 2>/dev/null

if [ $? -ne 0 ]; then
    echo "⚠ 依赖未安装,正在安装..."
    pip install torch pandas scipy shap numpy matplotlib seaborn scikit-learn openai zhipuai pillow -q
    echo "✓ 依赖安装完成"
else
    echo "✓ 依赖已安装"
fi

# 获取样本数量参数
NUM_SAMPLES=${1:-10}

# 运行批量分析
echo ""
echo "[3/3] 运行批量分析 (${NUM_SAMPLES}个样本)..."
echo "======================================================================"
echo ""

python run_trace_agent.py --mode batch --num-samples ${NUM_SAMPLES}

echo ""
echo "======================================================================"
echo "批量分析完成!"
echo "======================================================================"
echo ""
echo "查看输出:"
echo "  - 报告目录: output/report/"
echo "  - 图表目录: output/figures/"
echo "  - 证迹目录: output/traces/"
echo ""
