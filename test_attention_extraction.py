#!/usr/bin/env python3
"""
Test script for attention weight extraction
"""
import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.model import TransformerModel
from src.data_engine import load_dataset

def test_attention_extraction():
    print("="*70)
    print("Testing Attention Weight Extraction")
    print("="*70)

    # Load model
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load data to get input dimensions
    train_loader = load_dataset('train', batch_size=1)
    sample_data, sample_target, sample_leak = next(iter(train_loader))
    input_dim = sample_data.size(-1)
    print(f"Input dimension: {input_dim}")

    # Initialize model
    model = TransformerModel(input_dim=input_dim).to(device)
    model.load_state_dict(torch.load('logs/best_model.pth', map_location=device))
    model.eval()
    print("✓ Model loaded")

    # Prepare test data
    test_loader = load_dataset('val', batch_size=1)
    test_input, _, test_leak = next(iter(test_loader))
    test_input = test_input.to(device)
    test_leak = test_leak.to(device)

    print(f"\nTest input shape: {test_input.shape}")
    print(f"Test leak label: {test_leak.item()}")

    # Test attention extraction
    print("\n" + "-"*70)
    print("Extracting attention weights...")
    print("-"*70)

    try:
        attention_weights = model.extract_attention_weights(
            test_input,
            test_leak,
            layer_idx=-1
        )

        if attention_weights is not None:
            print(f"✓ Attention extraction successful!")
            print(f"  Shape: {attention_weights.shape}")
            print(f"  Expected: (B={test_input.size(0)}, num_heads=8, T={test_input.size(1)}, T={test_input.size(1)})")
            print(f"  Min value: {attention_weights.min():.6f}")
            print(f"  Max value: {attention_weights.max():.6f}")
            print(f"  Mean value: {attention_weights.mean():.6f}")

            # Analyze attention patterns
            attn_avg = attention_weights.mean(axis=(0, 1))  # (T, T)
            attention_received = attn_avg.sum(axis=0)  # (T,)

            import numpy as np
            top_10_timesteps = np.argsort(attention_received)[-10:][::-1]
            print(f"\n  Top 10 timesteps receiving attention: {top_10_timesteps.tolist()}")
            print(f"  Sequence length: {test_input.size(1)}")
            print(f"  Last 10% window starts at: {int(test_input.size(1) * 0.9)}")

            return True
        else:
            print("✗ Attention extraction returned None")
            return False

    except Exception as e:
        print(f"✗ Attention extraction failed with error:")
        print(f"  {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_attention_extraction()
    print("\n" + "="*70)
    if success:
        print("TEST PASSED: Attention extraction working correctly")
    else:
        print("TEST FAILED: Attention extraction needs debugging")
    print("="*70)
