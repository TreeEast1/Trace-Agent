#!/bin/bash
# TRACE-Agent Installation Script

echo "======================================================================"
echo "TRACE-Agent Installation"
echo "======================================================================"

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install pandas scipy shap numpy pytest scikit-learn
pip install matplotlib seaborn
pip install openai zhipuai
pip install pillow reportlab markdown pypandoc

echo ""
echo "======================================================================"
echo "Installation Complete"
echo "======================================================================"
echo ""
echo "Run system validation:"
echo "  python test_system.py"
echo ""
echo "Run TRACE-Agent:"
echo "  python run_trace_agent.py --mode single"
echo ""
