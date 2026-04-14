#!/usr/bin/env python3
"""
Test Zhipu GLM-4.1V vision LLM
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.llm_client import get_llm_client
import matplotlib.pyplot as plt
import numpy as np

print("="*70)
print("Testing Zhipu GLM-4.1V Vision LLM")
print("="*70)

# Create a test image (PNG format)
print("\n1. Creating test image...")
fig, ax = plt.subplots(figsize=(7, 5))
features = ['httemp026000701', 'httemp026000517', 'httemp026001017',
            'httemp026000717', 'httemp026000617']
values = [0.0058, 0.0023, 0.0022, 0.0018, 0.0010]

colors = plt.cm.viridis(np.linspace(0, 1, len(features)))
bars = ax.barh(range(len(features)), values, color=colors, edgecolor='black', linewidth=1.2)

ax.set_yticks(range(len(features)))
ax.set_yticklabels(features, fontsize=10)
ax.set_xlabel('Mean |SHAP Value|', fontsize=11, fontweight='bold')
ax.set_title('SHAP Feature Importance for SBLOCA Classification',
             fontsize=12, fontweight='bold', pad=15)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('/tmp/test_shap.png', format='png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Test image saved: /tmp/test_shap.png")

# Test Zhipu API
print("\n2. Testing Zhipu API...")
try:
    client = get_llm_client()

    if client.zhipu_client is None:
        print("✗ Zhipu client not initialized")
        sys.exit(1)

    print("✓ Zhipu client initialized")

    prompt = """Please analyze this SHAP feature importance chart for nuclear reactor SBLOCA detection.

Provide:
1. A brief caption (1-2 sentences)
2. Technical analysis (2-3 sentences) about which features are most important
3. Safety implications (1-2 sentences)

Keep the response concise and professional."""

    print("\n3. Calling Zhipu API...")
    response = client.analyze_image('/tmp/test_shap.png', prompt)

    print("\n" + "="*70)
    print("RESPONSE:")
    print("="*70)
    print(response)
    print("="*70)

    if "[Vision LLM Error:" in response or "[Error:" in response:
        print("\n✗ API call failed")
        sys.exit(1)
    else:
        print("\n✓ API call successful!")
        sys.exit(0)

except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
