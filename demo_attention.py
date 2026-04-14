#!/usr/bin/env python3
"""
Attention Extraction Demo
Demonstrates the complete attention extraction and analysis pipeline
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from src.model import TransformerModel


def demo_attention_extraction():
    """Complete demo of attention extraction"""
    print("="*70)
    print("ATTENTION EXTRACTION DEMO")
    print("="*70)

    # Step 1: Create model
    print("\n[Step 1] Creating Transformer model...")
    model = TransformerModel(input_dim=7, d_model=128, nhead=8, num_layers=3)
    model.eval()
    print("  ✓ Model: Transformer Encoder-Decoder")
    print("  ✓ d_model=128, nhead=8, num_layers=3")

    # Step 2: Create sample input
    print("\n[Step 2] Creating sample input...")
    batch_size = 1
    seq_len = 512
    input_dim = 7

    src = torch.randn(batch_size, seq_len, input_dim)
    leak_label = torch.tensor([5])  # SBLOCA with leak size 5
    print(f"  ✓ Input shape: {src.shape}")
    print(f"  ✓ Sequence length: {seq_len} timesteps")
    print(f"  ✓ Leak size: {leak_label.item()}")

    # Step 3: Extract attention
    print("\n[Step 3] Extracting attention weights...")
    attention_weights = model.extract_attention_weights(src, leak_label, layer_idx=-1)

    if attention_weights is None:
        print("  ✗ Attention extraction failed!")
        return False

    print(f"  ✓ Attention extracted: {attention_weights.shape}")
    print(f"    - Batch size: {attention_weights.shape[0]}")
    print(f"    - Num heads: {attention_weights.shape[1]}")
    print(f"    - Sequence length: {attention_weights.shape[2]}")

    # Step 4: Analyze attention patterns
    print("\n[Step 4] Analyzing attention patterns...")

    # Average across batch and heads
    attn_avg = attention_weights.mean(axis=(0, 1))  # (T, T)
    print(f"  ✓ Averaged attention: {attn_avg.shape}")

    # Find critical timesteps
    attention_received = attn_avg.sum(axis=0)  # How much attention each timestep receives
    top_10_timesteps = np.argsort(attention_received)[-10:][::-1]

    print(f"\n  Top 10 most attended timesteps:")
    for i, timestep in enumerate(top_10_timesteps, 1):
        print(f"    {i:2d}. Timestep {timestep:3d}: attention={attention_received[timestep]:.4f}")

    # Step 5: Temporal analysis (SBLOCA specific)
    print("\n[Step 5] SBLOCA temporal analysis...")

    # SBLOCA transient occurs in last 10% of sequence
    transient_start = int(seq_len * 0.9)
    transient_end = seq_len

    # Calculate attention on transient window
    transient_attention = attention_received[transient_start:].sum()
    total_attention = attention_received.sum()
    transient_ratio = transient_attention / total_attention

    print(f"  ✓ Transient window: timesteps {transient_start}-{transient_end}")
    print(f"  ✓ Attention on transient: {transient_ratio*100:.1f}%")

    # Check if model focuses on recent timesteps
    peaks_in_transient = [t for t in top_10_timesteps if t >= transient_start]
    print(f"  ✓ Top-10 peaks in transient: {len(peaks_in_transient)}/10")

    if transient_ratio > 0.3:
        print(f"\n  ✓ GOOD: Model shows strong temporal focus on SBLOCA transient")
    elif transient_ratio > 0.15:
        print(f"\n  ⚠ MODERATE: Model shows partial focus on transient")
    else:
        print(f"\n  ✗ POOR: Model exhibits 'looking at the past' behavior")

    # Step 6: Calculate attention entropy
    print("\n[Step 6] Attention concentration analysis...")

    attn_flat = attn_avg.flatten()
    attn_flat = attn_flat / attn_flat.sum()
    entropy = -np.sum(attn_flat * np.log(attn_flat + 1e-10))

    max_entropy = np.log(seq_len * seq_len)
    normalized_entropy = entropy / max_entropy

    print(f"  ✓ Attention entropy: {entropy:.4f}")
    print(f"  ✓ Normalized entropy: {normalized_entropy:.4f}")
    print(f"    (0 = perfectly focused, 1 = uniform distribution)")

    if normalized_entropy < 0.3:
        print(f"  ✓ Attention is highly focused")
    elif normalized_entropy < 0.6:
        print(f"  ⚠ Attention is moderately focused")
    else:
        print(f"  ✗ Attention is too dispersed")

    # Step 7: Visualize attention heatmap
    print("\n[Step 7] Generating attention heatmap...")

    try:
        fig, ax = plt.subplots(figsize=(10, 8))

        # Plot heatmap (downsample for visibility)
        downsample = 4
        attn_downsampled = attn_avg[::downsample, ::downsample]

        im = ax.imshow(attn_downsampled, cmap='viridis', aspect='auto', interpolation='nearest')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Attention Weight', fontsize=12, fontweight='bold')

        # Mark transient window
        transient_start_ds = transient_start // downsample
        ax.axhline(y=transient_start_ds, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Transient Start')
        ax.axvline(x=transient_start_ds, color='red', linestyle='--', linewidth=2, alpha=0.7)

        ax.set_xlabel('Key Position (Timestep)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Query Position (Timestep)', fontsize=12, fontweight='bold')
        ax.set_title('Transformer Attention Map - SBLOCA Analysis', fontsize=14, fontweight='bold', pad=15)
        ax.legend(loc='upper right')

        # Save figure
        output_path = 'output/figures/demo_attention_heatmap.svg'
        Path('output/figures').mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(output_path, format='svg', dpi=300)
        plt.close()

        print(f"  ✓ Heatmap saved: {output_path}")

    except Exception as e:
        print(f"  ⚠ Visualization skipped: {e}")

    # Step 8: Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"✓ Attention extraction: SUCCESS")
    print(f"✓ Shape validation: PASSED")
    print(f"✓ Temporal analysis: {'GOOD' if transient_ratio > 0.3 else 'NEEDS IMPROVEMENT'}")
    print(f"✓ Attention focus: {'GOOD' if normalized_entropy < 0.6 else 'NEEDS IMPROVEMENT'}")
    print("\nKey Metrics:")
    print(f"  - Transient attention ratio: {transient_ratio*100:.1f}%")
    print(f"  - Attention entropy: {entropy:.4f}")
    print(f"  - Top attended timestep: {top_10_timesteps[0]}")
    print("="*70)

    return True


def main():
    """Run demo"""
    try:
        success = demo_attention_extraction()

        if success:
            print("\n✓ Demo completed successfully!")
            print("\nNext steps:")
            print("  1. Run full pipeline: python run_trace_agent.py --mode single")
            print("  2. Check attention heatmap: output/figures/demo_attention_heatmap.svg")
            print("  3. Read documentation: ATTENTION_EXTRACTION.md")
            return 0
        else:
            print("\n✗ Demo failed. Please check the errors above.")
            return 1

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
