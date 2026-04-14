#!/bin/bash
# TRACE-Agent 快速运行脚本 (使用conda xai环境)

echo "======================================================================"
echo "TRACE-Agent 快速启动"
echo "======================================================================"

# 激活conda环境
echo ""
echo "[1/3] 激活conda环境 xai..."
eval "$(conda shell.bash hook)"
conda activate xai

if [ $? -ne 0 ]; then
    echo "✗ 错误: 无法激活conda环境 xai"
    echo "请先创建环境: conda create -n xai python=3.9"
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

# 运行TRACE-Agent
echo ""
echo "[3/3] 运行TRACE-Agent..."
echo "======================================================================"
echo ""

python run_trace_agent.py --mode single

echo ""
echo "======================================================================"
echo "运行完成!"
echo "======================================================================"
echo ""
echo "查看输出:"
echo "  - 报告: output/report/interpretability_report_*.md"
echo "  - 图表: output/figures/"
echo "  - 证迹: output/traces/"
echo ""
