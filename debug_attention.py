#!/usr/bin/env python3
"""
Debug script for attention weight extraction
"""
import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.model import TransformerModel
from src.data_engine import load_dataset

def debug_attention_extraction():
    print("="*70)
    print("Debugging Attention Weight Extraction")
    print("="*70)

    # Load model
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load data
    train_loader = load_dataset('train', batch_size=1)
    sample_data, sample_target, sample_leak = next(iter(train_loader))
    input_dim = sample_data.size(-1)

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

    # Debug: Check model structure
    print("\n" + "-"*70)
    print("Model Structure:")
    print("-"*70)
    print(f"Encoder layers: {len(model.encoder.layers)}")
    print(f"Target layer index: -1 (last layer)")
    target_layer = model.encoder.layers[-1]
    print(f"Target layer type: {type(target_layer)}")
    print(f"Has self_attn: {hasattr(target_layer, 'self_attn')}")
    if hasattr(target_layer, 'self_attn'):
        print(f"self_attn type: {type(target_layer.self_attn)}")

    # Debug: Manual attention extraction with detailed logging
    print("\n" + "-"*70)
    print("Manual Attention Extraction:")
    print("-"*70)

    attention_weights = []

    original_forward = target_layer.self_attn.forward

    def custom_forward(query, key, value, key_padding_mask=None,
                      need_weights=True, attn_mask=None, average_attn_weights=True):
        print(f"  → custom_forward called")
        print(f"    query shape: {query.shape}")
        print(f"    key shape: {key.shape}")
        print(f"    value shape: {value.shape}")
        print(f"    need_weights: {need_weights}")
        print(f"    average_attn_weights: {average_attn_weights}")

        # Call original with need_weights=True
        result = original_forward(
            query, key, value,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            attn_mask=attn_mask,
            average_attn_weights=False
        )

        print(f"    result type: {type(result)}")
        print(f"    result length: {len(result) if isinstance(result, tuple) else 'not tuple'}")

        if isinstance(result, tuple) and len(result) == 2:
            attn_output, attn_weights = result
            print(f"    attn_output shape: {attn_output.shape}")
            print(f"    attn_weights shape: {attn_weights.shape}")
            attention_weights.append(attn_weights)
        else:
            print(f"    WARNING: Unexpected result format")

        return result

    # Replace forward
    target_layer.self_attn.forward = custom_forward

    try:
        with torch.no_grad():
            src_emb = model._embed(test_input, test_leak)
            print(f"\nEmbedding shape: {src_emb.shape}")
            _ = model.encoder(src_emb)
            print(f"\nEncoder forward pass complete")

        print(f"\nAttention weights captured: {len(attention_weights)}")
        if attention_weights:
            attn = attention_weights[0]
            print(f"Attention shape: {attn.shape}")
            print(f"Attention dtype: {attn.dtype}")
            print(f"Attention device: {attn.device}")
            print(f"Attention min/max: {attn.min():.6f} / {attn.max():.6f}")
            return True
        else:
            print("ERROR: No attention weights captured!")
            return False

    except Exception as e:
        print(f"\nERROR during extraction:")
        print(f"  {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # Restore original
        target_layer.self_attn.forward = original_forward

if __name__ == "__main__":
    success = debug_attention_extraction()
    print("\n" + "="*70)
    if success:
        print("DEBUG PASSED: Attention extraction mechanism working")
    else:
        print("DEBUG FAILED: Need to fix attention extraction")
    print("="*70)
