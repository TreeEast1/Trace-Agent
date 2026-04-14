#!/usr/bin/env python3
"""
Quick Test - 快速验证核心功能
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import numpy as np

print("="*70)
print("TRACE-Agent 快速功能测试")
print("="*70)

# Test 1: Model Loading
print("\n[Test 1] 模型加载...")
try:
    from src.model import TransformerModel
    model = TransformerModel(input_dim=7)
    model.load_state_dict(torch.load('logs/best_model.pth', map_location='cpu'))
    model.eval()
    print("  ✓ 模型加载成功")
except Exception as e:
    print(f"  ✗ 模型加载失败: {e}")
    sys.exit(1)

# Test 2: Attention Extraction
print("\n[Test 2] Attention提取...")
try:
    src = torch.randn(1, 512, 7)
    leak_label = torch.tensor([5])
    attention = model.extract_attention_weights(src, leak_label)
    if attention is not None:
        print(f"  ✓ Attention提取成功: {attention.shape}")
    else:
        print("  ✗ Attention提取返回None")
except Exception as e:
    print(f"  ✗ Attention提取失败: {e}")

# Test 3: Feature Importance
print("\n[Test 3] 特征重要性计算...")
try:
    from src.interpreter import InterpreterAgent
    from src.data_engine import process_csv_data

    _, _, feature_names = process_csv_data()

    import json
    with open('config/knowledge_base.json') as f:
        kb = json.load(f)

    background_data = torch.randn(1, 512, 7)
    interpreter = InterpreterAgent(model, background_data, feature_names, kb, output_dir='output')

    importance, top_features, summary = interpreter.extract_shap_values(src, top_k=5)
    print(f"  ✓ 特征重要性计算成功")
    print(f"    Top features: {top_features}")
except Exception as e:
    print(f"  ✗ 特征重要性计算失败: {e}")
    import traceback
    traceback.print_exc()

# Test 4: Arbitrator
print("\n[Test 4] 仲裁逻辑...")
try:
    from src.arbitrator import ArbitratorAgent

    arbitrator = ArbitratorAgent('config/knowledge_base.json')

    # Mock evidence
    evidence = {
        'shap_analysis': {
            'top_k_features': top_features,
            'top_k_values': [0.5, 0.4, 0.3, 0.2, 0.1]
        },
        'attention_analysis': {
            'available': True,
            'critical_timesteps': [502, 498, 510, 495, 507]
        },
        'model_uncertainty': {
            'mean': 0.02
        },
        'metadata': {
            'input_shape': [1, 512, 7]
        }
    }

    result = arbitrator.arbitrate(evidence)
    print(f"  ✓ 仲裁完成")
    print(f"    Decision: {result['decision']}")
    print(f"    S_t: {result['scores']['S_t']:.3f}")
except Exception as e:
    print(f"  ✗ 仲裁失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*70)
print("✓ 核心功能测试完成!")
print("="*70)
print("\n现在可以运行完整pipeline:")
print("  bash run.sh")
